#!/usr/bin/env python3
"""Stage B — Compiler-in-the-Loop RLVR for Cairn Motif-Rust.

Directly optimizes a compact Rust model (2B-4B) against REAL parallel `rustc`/`clippy-driver`
compilation, unit tests, anti-cheat checks, and optional Phase-2 length shaping using:
- Default `dapo_drgrpo`: Dr.GRPO unbiased advantage + DAPO Clip-Higher [0.80, 1.28] + Dynamic Sampling
  (our empirically verified CAIRN-TR-2026-02 winner over Vanilla GRPO and SAPO+Tree-GRPO)
- `MGPO` difficulty weighting: w(q) = max(0.25, 4 * p(q) * (1 - p(q))) focusing updates at p(q) ~ 0.5
- Two-Phase `Long2Short` (`--reward-phase accuracy` vs `--reward-phase long2short`): zero premature
  length compression during Phase 1, conciseness bonus ONLY on passing code in Phase 2
- Beyond-the-80/20-Rule (gradient ONLY on top-20% highest-entropy fork tokens)
- Strict 3-way zero-leakage split:
  * Blind test: MultiPL-E [0..29] (30 tasks) + 21 Cairn Systems tasks (NEVER seen in training!)
  * Dev selection: MultiPL-E [30..45] (16 tasks)
  * RLVR training: MultiPL-E [46..155] (110 tasks)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs  # noqa: E402
from motif_rust.tasks import RustSystemsTask  # noqa: E402
from motif_rust.train_systems_tasks import TRAIN_SYSTEMS_TASKS  # noqa: E402
from motif_rust.verifier import (  # noqa: E402
    stitch_multiple_e_rust,
    stitch_standalone_rust,
    verify_batch_parallel,
    verify_rust_source,
)

SYSTEM_PROMPT = (
    "You are Motif-Rust, an expert Rust systems programmer. Write clean, idiomatic, safe Rust 2021 "
    "code using only the standard library (no `unsafe`, no `fn main()`). Output your final code inside "
    "a single ```rust code block."
)


def collect_eos_ids(tokenizer: Any, model: Any = None) -> set[int]:
    eos_ids: set[int] = set()
    candidates = [getattr(tokenizer, "eos_token_id", None)]
    if model is not None:
        candidates.append(getattr(getattr(model, "generation_config", None), "eos_token_id", None))
        candidates.append(getattr(getattr(model, "config", None), "eos_token_id", None))
    for c in candidates:
        if isinstance(c, int):
            eos_ids.add(c)
        elif isinstance(c, (list, tuple, set)):
            eos_ids.update(int(x) for x in c if x is not None)
    return eos_ids


def compute_mgpo_group_weight(
    passed: list[bool],
    rewards: list[float],
    *,
    min_weight: float = 0.25,
) -> float:
    """MGPO difficulty weight peaking at 1.0 when group pass probability p(q) = 0.5.

    If a group has mixed pass/fail outcomes, uses binary pass fraction p_hat = mean(passed).
    If all fail tests but some compile (dense compiler shaping), falls back to mean(rewards) so
    borrow-checker learning still gets informative weighting with floor `min_weight`.
    """
    if not rewards:
        return min_weight
    n_pass = sum(1 for x in passed if x)
    if 0 < n_pass < len(passed):
        p_hat = n_pass / len(passed)
    else:
        p_hat = sum(rewards) / len(rewards)
    p_hat = min(1.0, max(0.0, float(p_hat)))
    w = 4.0 * p_hat * (1.0 - p_hat)
    return round(max(min_weight, min(1.0, w)), 4)


def compute_sapo_or_dapo_loss(
    student_logprobs: Any,
    old_logprobs: Any,
    advantages: Any,
    active_mask: Any,
    *,
    algo: str = "dapo_drgrpo",
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.15,
) -> tuple[Any, dict[str, float]]:
    import torch

    log_ratio = torch.clamp(student_logprobs.float() - old_logprobs.detach().float(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.detach().float()
    mask = active_mask.float()
    denom = mask.sum().clamp(min=1.0)

    if algo == "sapo":
        tau = torch.where(adv > 0.0, torch.full_like(adv, sapo_tau_pos), torch.full_like(adv, sapo_tau_neg))
        gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
        per_tok = gate * adv
        gated_frac = (((ratio < 0.8) | (ratio > 1.28)).float() * mask).sum() / denom
    else:
        c_lo = 1.0 - clip_low
        c_hi = 1.0 + clip_high
        clipped = torch.clamp(ratio, min=c_lo, max=c_hi)
        per_tok = torch.minimum(ratio * adv, clipped * adv)
        is_clip = ((ratio < c_lo) & (adv < 0)) | ((ratio > c_hi) & (adv > 0))
        gated_frac = (is_clip.float() * mask).sum() / denom

    loss = -(per_tok * mask).sum() / denom
    approx_kl = (0.5 * (log_ratio ** 2) * mask).sum() / denom
    return loss, {
        "loss": float(loss.detach().item()),
        "approx_kl": float(approx_kl.detach().item()),
        "gate_frac": float(gated_frac.detach().item()),
        "active_tokens": float(mask.sum().detach().item()),
    }


def build_top_entropy_mask(entropies: Any, resp_mask: Any, *, quantile: float = 0.80, min_h: float = 0.25) -> Any:
    import torch

    mask = resp_mask.float()
    if quantile <= 0.0:
        return mask
    valid = entropies[mask > 0.5]
    if valid.numel() == 0:
        return mask
    q_val = float(torch.quantile(valid.float(), min(max(quantile, 0.0), 0.99)).item())
    thresh = max(q_val, min_h)
    he = ((entropies >= thresh) & (mask > 0.5)).float()
    for i in range(mask.size(0)):
        if mask[i].sum() > 0 and he[i].sum() == 0:
            row_h = torch.where(mask[i] > 0.5, entropies[i], torch.full_like(entropies[i], -1.0))
            he[i, int(row_h.argmax().item())] = 1.0
    return he


def _render_prompt(tokenizer: Any, task: MultiPLERustTask | RustSystemsTask) -> str:
    user_msg = task.format_instruct_prompt() if isinstance(task, MultiPLERustTask) else task.format_user_prompt()
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{user_msg}\n\nASSISTANT:\n"


def _resolve_init_adapter(spec: str | None) -> str | None:
    """Resolve an init adapter from a local directory, .tar.gz archive, Kaggle input search, or HF repo ID."""
    if not spec:
        return None
    p = Path(spec)
    if not p.exists() and (spec == "auto_kaggle" or spec.startswith("/kaggle/input")):
        kaggle_in = Path("/kaggle/input")
        if kaggle_in.exists():
            # Prefer extracted adapter_final/adapter_config.json, else adapter_final.tar.gz
            for cfg in sorted(kaggle_in.rglob("adapter_final/adapter_config.json")):
                print(f"[rlvr] Auto-discovered Kaggle adapter directory: {cfg.parent}", flush=True)
                return str(cfg.parent)
            for tgz in sorted(kaggle_in.rglob("adapter_final.tar.gz")):
                print(f"[rlvr] Auto-discovered Kaggle adapter tarball: {tgz}", flush=True)
                p = tgz
                break
    if p.exists() and p.is_file() and (p.name.endswith(".tar.gz") or p.name.endswith(".tgz")):
        extract_root = Path("/tmp/cairn_init_adapter")
        if extract_root.exists():
            shutil.rmtree(extract_root)
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p, "r:gz") as tf:
            tf.extractall(extract_root)
        if (extract_root / "adapter_config.json").exists():
            return str(extract_root)
        for child in extract_root.iterdir():
            if child.is_dir() and (child / "adapter_config.json").exists():
                return str(child)
        raise FileNotFoundError(f"No adapter_config.json found inside {p}")
    return spec


@dataclass
class RolloutGroup:
    task_id: str
    prompt_ids: list[int]
    resp_ids: list[list[int]]
    old_lps: list[list[float]]
    entropies: list[list[float]]
    rewards: list[float]
    compiled: list[bool]
    passed: list[bool]
    mgpo_weight: float = 1.0


def _sample_rollout(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[int], list[float], list[float], str]:
    import torch

    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_ids = collect_eos_ids(tokenizer, model)

    gen_kwargs: dict[str, Any] = {
        "input_ids": inp,
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "pad_token_id": pad_id,
        "return_dict_in_generate": True,
        "use_cache": True,
    }

    with torch.no_grad():
        try:
            out = model.generate(output_logits=True, **gen_kwargs)
            step_logits = out.logits
        except TypeError:
            out = model.generate(output_scores=True, **gen_kwargs)
            step_logits = out.scores

    gen_ids = out.sequences[0, len(prompt_ids) :].detach().cpu().tolist()
    if eos_ids:
        for idx, tid in enumerate(gen_ids):
            if tid in eos_ids:
                gen_ids = gen_ids[: idx + 1]
                break
    t_len = min(len(gen_ids), len(step_logits))
    gen_ids = gen_ids[:t_len]

    lps: list[float] = []
    ents: list[float] = []
    for start in range(0, t_len, 64):
        end = min(t_len, start + 64)
        chunk = torch.cat([step_logits[i] for i in range(start, end)], dim=0).float()
        log_p = torch.log_softmax(chunk, dim=-1)
        p = torch.exp(log_p)
        ent = -(p * log_p).sum(dim=-1)
        idx = torch.tensor(gen_ids[start:end], dtype=torch.long, device=log_p.device)
        sel_lp = log_p.gather(1, idx.unsqueeze(1)).squeeze(1)
        ents.extend(float(x) for x in ent.detach().cpu().tolist())
        lps.extend(float(x) for x in sel_lp.detach().cpu().tolist())
        del chunk, log_p, p, ent, sel_lp
    del out, step_logits

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return gen_ids, lps, ents, text


def _sample_rollout_group(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[list[int]], list[list[float]], list[list[float]], list[str]]:
    """Generate G rollouts in a single batched decode call (~4-5x faster on T4),
    then compute exact unscaled log-probs and Shannon entropy via chunked no-grad prefill.
    """
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = next(model.parameters()).device
    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    attn = torch.ones_like(inp)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_ids = collect_eos_ids(tokenizer, model)

    gen_kwargs: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "num_return_sequences": max(1, int(group_size)),
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "pad_token_id": pad_id,
        "use_cache": True,
    }
    if eos_ids:
        gen_kwargs["eos_token_id"] = sorted(int(x) for x in eos_ids)

    with torch.no_grad():
        seqs = model.generate(**gen_kwargs)

    seqs_cpu = seqs.detach().cpu()
    del seqs, inp, attn

    r_ids_list: list[list[int]] = []
    lps_list: list[list[float]] = []
    ents_list: list[list[float]] = []
    texts: list[str] = []

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for row_idx in range(seqs_cpu.shape[0]):
        gen_ids = seqs_cpu[row_idx, p_len:].tolist()
        if eos_ids:
            for idx, tid in enumerate(gen_ids):
                if tid in eos_ids:
                    gen_ids = gen_ids[: idx + 1]
                    break
        # Strip trailing pad tokens if generation terminated early via another EOS
        while len(gen_ids) > 1 and gen_ids[-1] == pad_id and (not eos_ids or pad_id not in eos_ids):
            gen_ids.pop()

        rl = len(gen_ids)
        lps: list[float] = []
        ents: list[float] = []
        if rl > 0:
            full_seq = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        out = model(input_ids=full_seq, use_cache=False)
                else:
                    out = model(input_ids=full_seq, use_cache=False)
                resp_logits = out.logits[0, p_len - 1 : p_len - 1 + rl, :]
                for start in range(0, rl, 64):
                    end = min(rl, start + 64)
                    chunk = resp_logits[start:end].float()
                    log_p = torch.log_softmax(chunk, dim=-1)
                    p = torch.exp(log_p)
                    ent = -(p * log_p).sum(dim=-1)
                    idx_t = torch.tensor(gen_ids[start:end], dtype=torch.long, device=log_p.device)
                    sel_lp = log_p.gather(1, idx_t.unsqueeze(1)).squeeze(1)
                    ents.extend(float(x) for x in ent.detach().cpu().tolist())
                    lps.extend(float(x) for x in sel_lp.detach().cpu().tolist())
                    del chunk, log_p, p, ent, sel_lp
                del out, resp_logits, full_seq

        r_ids_list.append(gen_ids)
        lps_list.append(lps)
        ents_list.append(ents)
        texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))

    return r_ids_list, lps_list, ents_list, texts


def _eval_dev_greedy(
    model: Any,
    tokenizer: Any,
    dev_tasks: list[MultiPLERustTask],
    *,
    max_new_tokens: int = 512,
) -> dict[str, float]:
    import torch

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    n_comp = 0
    n_pass = 0
    tot_toks = 0
    for task in dev_tasks:
        p_str = _render_prompt(tokenizer, task)
        enc = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)
        inp = enc["input_ids"].to(dev)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(dev)
        kw: dict[str, Any] = {
            "input_ids": inp,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if attn is not None:
            kw["attention_mask"] = attn
        with torch.no_grad():
            out = model.generate(**kw)
        gen_ids = out[0, inp.shape[1] :].detach().cpu().tolist()
        if eos_ids:
            for idx, tid in enumerate(gen_ids):
                if tid in eos_ids:
                    gen_ids = gen_ids[:idx]
                    break
        tot_toks += len(gen_ids)
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        full_src, ext = stitch_multiple_e_rust(task.prompt, raw, task.tests)
        ver = verify_rust_source(
            task_id=task.task_id,
            full_source=full_src,
            extracted_code=ext,
            use_clippy=False,
            total_tokens=len(gen_ids),
            length_penalty=False,
        )
        n_comp += int(ver.compiled)
        n_pass += int(ver.passed_tests)

    n = max(len(dev_tasks), 1)
    return {
        "dev_compile_pct": round(100.0 * n_comp / n, 2),
        "dev_pass_pct": round(100.0 * n_pass / n, 2),
        "dev_mean_tokens": round(tot_toks / n, 1),
    }


def main() -> int:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description="Motif-Rust Stage B Compiler-in-the-Loop RLVR")
    p.add_argument("--model", required=True)
    p.add_argument("--init-adapter", default=None, help="Optional Stage A SFT LoRA adapter (dir, .tar.gz, or HF repo)")
    p.add_argument("--out-dir", default="runs/rlvr_rust")
    p.add_argument("--algo", choices=["dapo_drgrpo", "sapo"], default="dapo_drgrpo")
    p.add_argument(
        "--reward-phase",
        choices=["accuracy", "long2short", "v2_pass_focus"],
        default="accuracy",
        help="Phase 1 = accuracy, Phase 2 = long2short, v2_pass_focus = 0.15 compile / +0.75 pass tests (breaks compile-only optimum)",
    )
    p.add_argument("--systems-dev-count", type=int, default=0, help="Hold out last N TRAIN_SYSTEMS_TASKS as zero-leakage Systems dev split")
    p.add_argument("--no-mgpo", action="store_true", help="Disable MGPO p(q)*(1-p(q)) difficulty weighting")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--entropy-quantile", type=float, default=0.80)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dev-offset", type=int, default=30, help="Disjoint MultiPL-E dev start (0..29 stays blind test)")
    p.add_argument("--dev-limit", type=int, default=16)
    p.add_argument("--train-offset", type=int, default=46, help="Disjoint MultiPL-E RLVR train start (46..155 = 110 tasks)")
    p.add_argument(
        "--systems-ratio",
        type=float,
        default=0.5,
        help="Fraction of prompts per RLVR step drawn from the 20 disjoint Rust systems training tasks (0.0..1.0)",
    )
    p.add_argument("--eval-every-steps", type=int, default=20, help="Periodic dev Pass@1 checkpointing (0=off)")
    p.add_argument("--eval-after", action="store_true", help="Run blind held-out eval on adapter_final after RLVR")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    use_mgpo = not args.no_mgpo
    length_penalty = args.reward_phase == "long2short"
    pass_focus = args.reward_phase == "v2_pass_focus"

    # Strict 3-way zero-leakage split:
    # [0..29] + 21 Cairn Systems = blind test; [dev_offset..dev_offset+dev_limit-1] + optional sys dev = dev; rest = RL train
    train_me_tasks = load_multiple_e_humaneval_rs(offset=args.train_offset)
    if args.systems_dev_count > 0:
        train_sys_tasks = list(TRAIN_SYSTEMS_TASKS[: -args.systems_dev_count])
        sys_dev_tasks: list[RustSystemsTask] = list(TRAIN_SYSTEMS_TASKS[-args.systems_dev_count :])
    else:
        train_sys_tasks = list(TRAIN_SYSTEMS_TASKS)
        sys_dev_tasks = []
    if not train_me_tasks:
        raise RuntimeError("No MultiPL-E Rust training tasks loaded.")
    dev_tasks: list[MultiPLERustTask] = []
    if args.eval_every_steps > 0:
        dev_tasks = load_multiple_e_humaneval_rs(offset=args.dev_offset, limit=args.dev_limit)
    print(
        f"[rlvr] algo={args.algo} phase={args.reward_phase} pass_focus={pass_focus} mgpo={use_mgpo} | "
        f"train={len(train_me_tasks)} MultiPL-E (offset={args.train_offset}) + {len(train_sys_tasks)} disjoint Systems "
        f"(systems_ratio={args.systems_ratio}), dev={len(dev_tasks)} MultiPL-E + {len(sys_dev_tasks)} Systems; "
        "blind test=[0..29] + 21 Cairn Systems.",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, token=token)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    native_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    is_nanbeige = "nanbeige" in args.model.lower()
    device_map: Any = "auto" if torch.cuda.is_available() else None
    if is_nanbeige and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 13.0:
            device_map = {"": 0}

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": device_map,
        "token": token,
    }
    if args.load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if native_bf16 else torch.float16,
        )
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16 if native_bf16 else torch.float16

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    init_adapter_resolved = _resolve_init_adapter(args.init_adapter)
    if init_adapter_resolved:
        print(f"[rlvr] Continuing from Stage A SFT adapter: {init_adapter_resolved}", flush=True)
        model = PeftModel.from_pretrained(model, init_adapter_resolved, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )
        model = get_peft_model(model, peft_cfg)

    trainable = []
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.float()
            trainable.append(param)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    best_dev_score: tuple[float, float] = (-1.0, -1.0)
    best_ckpt_dir: Path | None = None
    dev_history: list[dict[str, Any]] = []

    def _eval_dev_all() -> dict[str, float]:
        d_me = _eval_dev_greedy(model, tok, dev_tasks)
        if sys_dev_tasks:
            s_comp = 0
            s_pass = 0
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True
            eos_set = collect_eos_ids(tok, model)
            for stask in sys_dev_tasks:
                p_str = _render_prompt(tok, stask)
                enc = tok(p_str, return_tensors="pt", add_special_tokens=False)
                inp = enc["input_ids"].to(dev)
                am = enc.get("attention_mask")
                gkw: dict[str, Any] = {
                    "input_ids": inp,
                    "max_new_tokens": 768,
                    "do_sample": False,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if am is not None:
                    gkw["attention_mask"] = am.to(dev)
                with torch.no_grad():
                    out_g = model.generate(**gkw)
                g_ids = out_g[0, inp.shape[1] :].detach().cpu().tolist()
                if eos_set:
                    for ii, tid in enumerate(g_ids):
                        if tid in eos_set:
                            g_ids = g_ids[:ii]
                            break
                raw_s = tok.decode(g_ids, skip_special_tokens=True)
                fsrc, ext = stitch_standalone_rust(raw_s, stask.test_harness)
                sv = verify_rust_source(
                    task_id=stask.task_id, full_source=fsrc, extracted_code=ext, use_clippy=True, length_penalty=False
                )
                s_comp += int(sv.compiled)
                s_pass += int(sv.passed_tests)
            ns = max(len(sys_dev_tasks), 1)
            d_me["sys_dev_compile_pct"] = round(100.0 * s_comp / ns, 2)
            d_me["sys_dev_pass_pct"] = round(100.0 * s_pass / ns, 2)
            d_me["combined_dev_score"] = round(0.5 * d_me["dev_pass_pct"] + 0.5 * d_me["sys_dev_pass_pct"], 2)
        else:
            d_me["combined_dev_score"] = d_me["dev_pass_pct"]
        return d_me

    if dev_tasks:
        d0 = _eval_dev_all()
        d0["step"] = 0
        dev_history.append(d0)
        (out_dir / "rlvr_dev_history.json").write_text(json.dumps(dev_history, indent=2), encoding="utf-8")
        best_dev_score = (d0["combined_dev_score"], d0["dev_compile_pct"])
        step0_dir = out_dir / "adapter_step_000"
        model.save_pretrained(step0_dir)
        tok.save_pretrained(step0_dir)
        best_ckpt_dir = step0_dir
        print(
            f"[rlvr dev step 000] me_pass={d0['dev_pass_pct']:.1f}% comp={d0['dev_compile_pct']:.1f}% "
            f"sys_pass={d0.get('sys_dev_pass_pct', 0.0):.1f}% sys_comp={d0.get('sys_dev_compile_pct', 0.0):.1f}% "
            f"comb={d0['combined_dev_score']:.1f}%",
            flush=True,
        )

    metrics_path = out_dir / "rlvr_metrics.jsonl"
    t0 = time.perf_counter()

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for step in range(1, args.steps + 1):
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True

            chosen: list[MultiPLERustTask | RustSystemsTask] = []
            ratio = min(max(args.systems_ratio, 0.0), 1.0)
            n_sys = sum(1 for _ in range(args.prompts_per_step) if random.random() < ratio)
            n_me = max(0, args.prompts_per_step - n_sys)
            if n_sys > 0:
                chosen.extend(random.sample(train_sys_tasks, k=min(n_sys, len(train_sys_tasks))))
            if n_me > 0:
                chosen.extend(random.sample(train_me_tasks, k=min(n_me, len(train_me_tasks))))
            groups: list[RolloutGroup] = []
            for t_idx, task in enumerate(chosen):
                p_str = _render_prompt(tok, task)
                p_ids = tok.encode(p_str, add_special_tokens=False)
                r_ids_list, lps_list, ents_list, texts = _sample_rollout_group(
                    model,
                    tok,
                    p_ids,
                    group_size=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + step * 1000 + t_idx * 50,
                )

                # Parallel real rustc/clippy verification across all G candidates!
                batch_items = []
                for g_idx, txt in enumerate(texts):
                    if isinstance(task, MultiPLERustTask):
                        full_src, ext = stitch_multiple_e_rust(task.prompt, txt, task.tests)
                        use_clippy = False
                    else:
                        full_src, ext = stitch_standalone_rust(txt, task.test_harness)
                        use_clippy = True
                    batch_items.append(
                        {
                            "task_id": task.task_id,
                            "full_source": full_src,
                            "extracted_code": ext,
                            "use_clippy": use_clippy,
                            "total_tokens": len(r_ids_list[g_idx]),
                            "length_penalty": length_penalty,
                            "pass_focus": pass_focus,
                        }
                    )
                verifs = verify_batch_parallel(batch_items, max_workers=min(4, args.group_size))
                g_rewards = [v.shaped_reward for v in verifs]
                g_passed = [v.passed_tests for v in verifs]
                mgpo_w = compute_mgpo_group_weight(g_passed, g_rewards) if use_mgpo else 1.0
                groups.append(
                    RolloutGroup(
                        task_id=task.task_id,
                        prompt_ids=p_ids,
                        resp_ids=r_ids_list,
                        old_lps=lps_list,
                        entropies=ents_list,
                        rewards=g_rewards,
                        compiled=[v.compiled for v in verifs],
                        passed=g_passed,
                        mgpo_weight=mgpo_w,
                    )
                )

            # Dynamic Sampling (DAPO): retain only groups with non-zero reward variance
            active = [g for g in groups if (max(g.rewards) - min(g.rewards)) > 1e-6]
            all_r = [r for g in groups for r in g.rewards]
            all_comp = [c for g in groups for c in g.compiled]
            all_pass = [ok for g in groups for ok in g.passed]
            all_toks = [len(ids) for g in groups for ids in g.resp_ids]
            all_h = [h for g in groups for seq in g.entropies for h in seq]
            mean_mgpo_w = sum(g.mgpo_weight for g in active) / max(len(active), 1) if active else 0.0

            rec: dict[str, Any] = {
                "step": step,
                "algo": args.algo,
                "reward_phase": args.reward_phase,
                "mean_reward": round(sum(all_r) / max(len(all_r), 1), 4),
                "compile_rate": round(sum(all_comp) / max(len(all_comp), 1), 4),
                "pass_rate": round(sum(all_pass) / max(len(all_pass), 1), 4),
                "mean_tokens": round(sum(all_toks) / max(len(all_toks), 1), 1),
                "mean_entropy": round(sum(all_h) / max(len(all_h), 1), 4),
                "mean_mgpo_weight": round(mean_mgpo_w, 4),
                "active_groups": len(active),
                "skipped_groups": len(groups) - len(active),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }

            if active:
                # Pack sequences and compute Dr.GRPO unbiased advantages weighted by MGPO w(q)
                seqs, p_lens, r_lens, old_lp_rows, ent_rows, adv_rows = [], [], [], [], [], []
                for g in active:
                    mean_r = sum(g.rewards) / len(g.rewards)
                    for i in range(len(g.resp_ids)):
                        if not g.resp_ids[i]:
                            continue
                        seqs.append(g.prompt_ids + g.resp_ids[i])
                        p_lens.append(len(g.prompt_ids))
                        r_lens.append(len(g.resp_ids[i]))
                        old_lp_rows.append(g.old_lps[i])
                        ent_rows.append(g.entropies[i])
                        adv_rows.append((g.rewards[i] - mean_r) * g.mgpo_weight)

                b = len(seqs)
                max_seq = max(len(s) for s in seqs)
                max_r = max(r_lens)
                full_ids = torch.full((b, max_seq), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((b, max_seq), dtype=torch.long)
                old_lp_t = torch.zeros((b, max_r), dtype=torch.float32)
                ent_t = torch.zeros((b, max_r), dtype=torch.float32)
                adv_t = torch.zeros((b, max_r), dtype=torch.float32)
                resp_mask = torch.zeros((b, max_r), dtype=torch.float32)

                for i in range(b):
                    s = seqs[i]
                    rl = r_lens[i]
                    full_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    attn_mask[i, : len(s)] = 1
                    old_lp_t[i, :rl] = torch.tensor(old_lp_rows[i][:rl], dtype=torch.float32)
                    ent_t[i, :rl] = torch.tensor(ent_rows[i][:rl], dtype=torch.float32)
                    adv_t[i, :rl] = adv_rows[i]
                    resp_mask[i, :rl] = 1.0

                act_mask = build_top_entropy_mask(ent_t, resp_mask, quantile=args.entropy_quantile)

                model.train()
                if hasattr(model, "config"):
                    model.config.use_cache = False

                last_loss, last_gnorm, last_kl = 0.0, 0.0, 0.0
                for _ in range(args.ppo_epochs):
                    opt.zero_grad(set_to_none=True)
                    acc_l, acc_kl = 0.0, 0.0
                    for i in range(b):
                        sub_ids = full_ids[i : i + 1].to(dev)
                        sub_attn = attn_mask[i : i + 1].to(dev)
                        if use_amp:
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                out = model(input_ids=sub_ids, attention_mask=sub_attn)
                        else:
                            out = model(input_ids=sub_ids, attention_mask=sub_attn)
                        logits = out.logits
                        odev = logits.device
                        pl, rl = p_lens[i], r_lens[i]
                        # Shift: logits[pl-1 : pl-1+rl] predicts sub_ids[pl : pl+rl]
                        slice_logits = logits[0, pl - 1 : pl - 1 + rl, :].float()
                        target_ids = sub_ids[0, pl : pl + rl].to(odev)
                        lp = torch.log_softmax(slice_logits, dim=-1).gather(1, target_ids.unsqueeze(1)).squeeze(1)
                        loss, m = compute_sapo_or_dapo_loss(
                            lp.unsqueeze(0),
                            old_lp_t[i : i + 1, :rl].to(odev),
                            adv_t[i : i + 1, :rl].to(odev),
                            act_mask[i : i + 1, :rl].to(odev),
                            algo=args.algo,
                        )
                        (loss / b).backward()
                        acc_l += m["loss"] / b
                        acc_kl += m["approx_kl"] / b
                        del out, logits, slice_logits, lp, loss
                    gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                    opt.step()
                    last_loss, last_gnorm, last_kl = acc_l, gnorm, acc_kl

                rec.update(
                    {
                        "loss": round(last_loss, 5),
                        "grad_norm": round(last_gnorm, 4),
                        "approx_kl": round(last_kl, 5),
                        "updated": True,
                    }
                )
            else:
                rec.update({"loss": 0.0, "grad_norm": 0.0, "approx_kl": 0.0, "updated": False})

            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(
                f"[rlvr {step:03d}/{args.steps:03d}] comp={rec['compile_rate']*100:5.1f}% "
                f"pass={rec['pass_rate']*100:5.1f}% r={rec['mean_reward']:.3f} "
                f"w={rec['mean_mgpo_weight']:.2f} toks={rec['mean_tokens']:5.1f} H={rec['mean_entropy']:.3f} "
                f"upd={rec['updated']} gnorm={rec['grad_norm']:.3f} t={rec['elapsed_sec']:.0f}s",
                flush=True,
            )

            if dev_tasks and (step % args.eval_every_steps == 0 or step == args.steps):
                d_res = _eval_dev_all()
                d_res["step"] = step
                dev_history.append(d_res)
                (out_dir / "rlvr_dev_history.json").write_text(json.dumps(dev_history, indent=2), encoding="utf-8")
                step_dir = out_dir / f"adapter_step_{step:03d}"
                model.save_pretrained(step_dir)
                tok.save_pretrained(step_dir)
                score = (d_res["combined_dev_score"], d_res["dev_compile_pct"])
                if score >= best_dev_score:
                    best_dev_score = score
                    best_ckpt_dir = step_dir
                print(
                    f"[rlvr dev step {step:03d}] me_pass={d_res['dev_pass_pct']:.1f}% comp={d_res['dev_compile_pct']:.1f}% "
                    f"sys_pass={d_res.get('sys_dev_pass_pct', 0.0):.1f}% sys_comp={d_res.get('sys_dev_compile_pct', 0.0):.1f}% "
                    f"comb={d_res['combined_dev_score']:.1f}% (best={best_dev_score[0]:.1f}%)",
                    flush=True,
                )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ckpt = out_dir / "adapter_final"
    if best_ckpt_dir is not None and best_ckpt_dir.exists():
        if ckpt.exists():
            shutil.rmtree(ckpt)
        shutil.copytree(best_ckpt_dir, ckpt)
        print(f"[select] Promoted best dev checkpoint `{best_ckpt_dir.name}` -> {ckpt}", flush=True)
    else:
        model.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
    print(f"[done] Saved Motif-Rust RLVR LoRA adapter to {ckpt}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.eval_after:
        eval_out = out_dir / "final_eval"
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "eval_rust.py"),
            "--models",
            args.model,
            "--model-alias",
            f"{args.model.split('/')[-1]}+rlvr_{args.algo}_{args.reward_phase}",
            "--adapter-path",
            str(ckpt),
            "--suite",
            "both",
            "--limit",
            "30",
            "--max-new-tokens",
            "1024",
            "--repair-turns",
            "1",
            "--out-dir",
            str(eval_out),
        ]
        if args.load_in_4bit:
            cmd.append("--load-in-4bit")
        print("[eval-after] Running blind held-out evaluation on MultiPL-E [0..29] + 21 Cairn Systems...", flush=True)
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
