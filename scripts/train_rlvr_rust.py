#!/usr/bin/env python3
"""Stage B — Compiler-in-the-Loop RLVR for Cairn Motif-Rust.

Directly optimizes a compact Rust model (2B-4B) against REAL parallel `rustc`/`clippy-driver`
compilation, unit tests, anti-cheat checks, and token budgets using:
- SAPO (Qwen arXiv:2511.20347 smooth asymmetric sigmoid gate) OR Dr.GRPO + DAPO Clip-Higher
- Dynamic Sampling (skip 0/G and G/G zero-variance groups)
- Beyond-the-80/20-Rule (gradient ONLY on top-20% highest-entropy fork tokens)
- Zero-leakage training split: trains ONLY on MultiPL-E humaneval-rs [30..155] (126 tasks),
  keeping MultiPL-E [0..29] (30 tasks) and all 21 Cairn Systems tasks 100% held-out!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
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
from motif_rust.verifier import (  # noqa: E402
    stitch_multiple_e_rust,
    verify_batch_parallel,
)

SYSTEM_PROMPT = (
    "You are Motif-Rust, an expert Rust systems programmer. Write clean, idiomatic, safe Rust 2021 "
    "code using only the standard library (no `unsafe`, no `fn main()`). Output your final code inside "
    "a single ```rust code block."
)


def compute_sapo_or_dapo_loss(
    student_logprobs: Any,
    old_logprobs: Any,
    advantages: Any,
    active_mask: Any,
    *,
    algo: str = "sapo",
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


def _render_prompt(tokenizer: Any, task: MultiPLERustTask) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.format_instruct_prompt()},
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
    return f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{task.format_instruct_prompt()}\n\nASSISTANT:\n"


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
    eos_id = tokenizer.eos_token_id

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
    if eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id

    with torch.no_grad():
        try:
            out = model.generate(output_logits=True, **gen_kwargs)
            step_logits = out.logits
        except TypeError:
            out = model.generate(output_scores=True, **gen_kwargs)
            step_logits = out.scores

    gen_ids = out.sequences[0, len(prompt_ids) :].detach().cpu().tolist()
    if eos_id is not None and eos_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(eos_id) + 1]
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


def main() -> int:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description="Motif-Rust Stage B Compiler-in-the-Loop RLVR")
    p.add_argument("--model", required=True)
    p.add_argument("--init-adapter", default=None, help="Optional Stage A Strandset SFT LoRA adapter")
    p.add_argument("--out-dir", default="runs/rlvr_rust")
    p.add_argument("--algo", choices=["sapo", "dapo_drgrpo"], default="sapo")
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
    p.add_argument("--train-offset", type=int, default=30, help="MultiPL-E train start index (0..29 held out!)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    # Zero-leakage train tasks: MultiPL-E humaneval-rs [30..155] (126 tasks)
    train_tasks = load_multiple_e_humaneval_rs(offset=args.train_offset)
    if not train_tasks:
        raise RuntimeError("No MultiPL-E Rust training tasks loaded.")
    print(
        f"[rlvr] Loaded {len(train_tasks)} disjoint MultiPL-E train tasks (offset={args.train_offset}; 0..{args.train_offset-1} + 21 Cairn Systems held out).",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, token=token)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    native_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto" if torch.cuda.is_available() else None,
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

    if args.init_adapter:
        print(f"[rlvr] Continuing from Stage A SFT adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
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

    metrics_path = out_dir / "rlvr_metrics.jsonl"
    t0 = time.perf_counter()

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for step in range(1, args.steps + 1):
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True

            chosen = random.sample(train_tasks, k=min(args.prompts_per_step, len(train_tasks)))
            groups: list[RolloutGroup] = []
            for t_idx, task in enumerate(chosen):
                p_str = _render_prompt(tok, task)
                p_ids = tok.encode(p_str, add_special_tokens=False)
                r_ids_list, lps_list, ents_list, texts = [], [], [], []
                for g_idx in range(args.group_size):
                    g_ids, g_lps, g_ents, g_txt = _sample_rollout(
                        model,
                        tok,
                        p_ids,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=args.seed + step * 1000 + t_idx * 50 + g_idx,
                    )
                    r_ids_list.append(g_ids)
                    lps_list.append(g_lps)
                    ents_list.append(g_ents)
                    texts.append(g_txt)

                # Parallel real rustc verification across all G candidates!
                batch_items = []
                for g_idx, txt in enumerate(texts):
                    full_src, ext = stitch_multiple_e_rust(task.prompt, txt, task.tests)
                    batch_items.append(
                        {
                            "task_id": task.task_id,
                            "full_source": full_src,
                            "extracted_code": ext,
                            "use_clippy": False,
                            "total_tokens": len(r_ids_list[g_idx]),
                        }
                    )
                verifs = verify_batch_parallel(batch_items, max_workers=min(4, args.group_size))
                groups.append(
                    RolloutGroup(
                        task_id=task.task_id,
                        prompt_ids=p_ids,
                        resp_ids=r_ids_list,
                        old_lps=lps_list,
                        entropies=ents_list,
                        rewards=[v.shaped_reward for v in verifs],
                        compiled=[v.compiled for v in verifs],
                        passed=[v.passed_tests for v in verifs],
                    )
                )

            # Dynamic Sampling (DAPO): retain only groups with non-zero reward variance
            active = [g for g in groups if (max(g.rewards) - min(g.rewards)) > 1e-6]
            all_r = [r for g in groups for r in g.rewards]
            all_comp = [c for g in groups for c in g.compiled]
            all_pass = [ok for g in groups for ok in g.passed]
            all_toks = [len(ids) for g in groups for ids in g.resp_ids]
            all_h = [h for g in groups for seq in g.entropies for h in seq]

            rec: dict[str, Any] = {
                "step": step,
                "algo": args.algo,
                "mean_reward": round(sum(all_r) / max(len(all_r), 1), 4),
                "compile_rate": round(sum(all_comp) / max(len(all_comp), 1), 4),
                "pass_rate": round(sum(all_pass) / max(len(all_pass), 1), 4),
                "mean_tokens": round(sum(all_toks) / max(len(all_toks), 1), 1),
                "mean_entropy": round(sum(all_h) / max(len(all_h), 1), 4),
                "active_groups": len(active),
                "skipped_groups": len(groups) - len(active),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }

            if active:
                # Pack sequences and compute Dr.GRPO unbiased advantages (r - mean(r))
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
                        adv_rows.append(g.rewards[i] - mean_r)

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
                f"toks={rec['mean_tokens']:5.1f} H={rec['mean_entropy']:.3f} "
                f"upd={rec['updated']} gnorm={rec['grad_norm']:.3f} t={rec['elapsed_sec']:.0f}s",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ckpt = out_dir / "adapter_final"
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    print(f"[done] Saved Motif-Rust RLVR LoRA adapter to {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
