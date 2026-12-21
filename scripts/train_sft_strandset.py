#!/usr/bin/env python3
"""Stage A — Curated Streaming SFT on Fortytwo-Network/Strandset-Rust-v1 (Apache 2.0).

Trains LoRA adapters (`r=32, alpha=64, target_modules="all-linear"`) strictly on high-signal,
safe Rust engineering tasks (`code_generation`, `bug_detection`, `code_review`, `code_refactoring`,
`code_optimization`), masking prompt tokens so loss computes ONLY on the Rust assistant response.

Implements Late-2026 <=5B post-training best practices:
- Broad high-signal SFT (thousands of verified examples, never <1k LIMO/s1K collapse)
- Zero-leakage periodic Dev Pass@1 evaluation on MultiPL-E [30..45] (keeping [0..29] + 21 Cairn
  Systems 100% blind held-out)
- Pass@K checkpoint selection & Top-K LoRA weight averaging (VibeThinker-3B lesson) instead of val_loss
- Multi-EOS & FP32 master LoRA stability on single T4 (15 GB) or Kaggle 2xT4 (29 GB)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motif_rust.datasets import (  # noqa: E402
    MultiPLERustTask,
    load_multiple_e_humaneval_rs,
    stream_strandset_sft_pairs,
)
from motif_rust.verifier import stitch_multiple_e_rust, verify_rust_source  # noqa: E402

DEV_SYSTEM_PROMPT = (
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


def encode_sft_sample(tokenizer: Any, item: dict[str, str], max_seq_len: int) -> tuple[list[int], list[int]] | None:
    sys_txt = item.get("system") or DEV_SYSTEM_PROMPT
    usr_txt = item.get("user") or item.get("prompt") or ""
    ast_txt = item.get("assistant") or item.get("response") or ""
    if not usr_txt or not ast_txt:
        return None
    prompt_msgs = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": usr_txt},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": ast_txt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if full_text.startswith(prompt_text):
        r_ids = tokenizer.encode(full_text[len(prompt_text) :], add_special_tokens=False)
        f_ids = p_ids + r_ids
        prompt_len = len(p_ids)
    else:
        f_ids = tokenizer.encode(full_text, add_special_tokens=False)
        prompt_len = 0
        while prompt_len < len(p_ids) and prompt_len < len(f_ids) and p_ids[prompt_len] == f_ids[prompt_len]:
            prompt_len += 1

    if len(f_ids) <= prompt_len + 8 or len(f_ids) > max_seq_len:
        return None
    labels = [-100] * prompt_len + f_ids[prompt_len:]
    return f_ids, labels


def average_lora_checkpoints(ckpt_dirs: list[Path], out_dir: Path) -> Path:
    """Average LoRA adapter weights equally across top-K Pass@1 checkpoints (VibeThinker recipe)."""
    import torch

    if not ckpt_dirs:
        raise ValueError("ckpt_dirs must be non-empty.")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata & tokenizer files from the highest-ranked checkpoint
    best_src = ckpt_dirs[0]
    for f in best_src.iterdir():
        if f.is_file() and f.name not in {"adapter_model.safetensors", "adapter_model.bin"}:
            shutil.copy2(f, out_dir / f.name)

    use_safetensors = (best_src / "adapter_model.safetensors").exists()
    state_dicts: list[dict[str, Any]] = []
    if use_safetensors:
        from safetensors.torch import load_file, save_file

        for d in ckpt_dirs:
            state_dicts.append(load_file(str(d / "adapter_model.safetensors")))
        merged = {}
        for k in state_dicts[0]:
            stacked = torch.stack([sd[k].float() for sd in state_dicts], dim=0).mean(dim=0)
            merged[k] = stacked.to(state_dicts[0][k].dtype)
        save_file(merged, str(out_dir / "adapter_model.safetensors"))
    else:
        for d in ckpt_dirs:
            state_dicts.append(torch.load(d / "adapter_model.bin", map_location="cpu", weights_only=True))
        merged = {}
        for k in state_dicts[0]:
            stacked = torch.stack([sd[k].float() for sd in state_dicts], dim=0).mean(dim=0)
            merged[k] = stacked.to(state_dicts[0][k].dtype)
        torch.save(merged, out_dir / "adapter_model.bin")
    return out_dir


def evaluate_dev_pass_at_1(
    model: Any,
    tokenizer: Any,
    dev_tasks: list[MultiPLERustTask],
    *,
    max_new_tokens: int = 512,
) -> dict[str, float]:
    """Run fast greedy Pass@1 verification on the disjoint dev split (e.g. MultiPL-E [30..45])."""
    import torch

    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    n_comp = 0
    n_pass = 0
    tot_toks = 0
    t0 = time.perf_counter()

    for task in dev_tasks:
        msgs = [
            {"role": "system", "content": DEV_SYSTEM_PROMPT},
            {"role": "user", "content": task.format_instruct_prompt()},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        inp = enc["input_ids"].to(dev)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(dev)

        gen_kw: dict[str, Any] = {
            "input_ids": inp,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if attn is not None:
            gen_kw["attention_mask"] = attn
        with torch.no_grad():
            out = model.generate(**gen_kw)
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

    if hasattr(model, "config") and prev_cache is not None:
        model.config.use_cache = prev_cache
    if was_training:
        model.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = max(len(dev_tasks), 1)
    return {
        "dev_n": len(dev_tasks),
        "dev_compile_pct": round(100.0 * n_comp / n, 2),
        "dev_pass_pct": round(100.0 * n_pass / n, 2),
        "dev_mean_tokens": round(tot_toks / n, 1),
        "dev_eval_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description="Motif-Rust Stage A SFT on Strandset-Rust-v1")
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", default="runs/sft_strandset")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--max-samples", type=int, default=4000)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--eval-every-steps", type=int, default=100, help="Dev Pass@1 checkpoint interval (0=off)")
    p.add_argument("--dev-offset", type=int, default=30, help="Disjoint MultiPL-E dev offset (0..29 stays blind test)")
    p.add_argument("--dev-limit", type=int, default=16)
    p.add_argument("--merge-top-k", type=int, default=2, help="Average top-K Pass@1 LoRA checkpoints (>=2)")
    p.add_argument("--eval-after", action="store_true", help="Run full blind eval on adapter_final after SFT")
    p.add_argument("--init-adapter", default=None, help="Optional existing LoRA adapter dir or .tar.gz to warm-start from (v2)")
    p.add_argument("--repair-jsonl", default=None, help="Optional JSONL of verified Systems repair pairs (Motif-Rust v2)")
    p.add_argument("--repair-every", type=int, default=4, help="Interleave 1 repair trajectory every N Strandset samples")
    p.add_argument("--systems-dev-count", type=int, default=0, help="Hold out last N TRAIN_SYSTEMS_TASKS as zero-leakage Systems dev split")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    dev_tasks: list[MultiPLERustTask] = []
    sys_dev_tasks: list[Any] = []
    sys_dev_ids: set[str] = set()
    if args.systems_dev_count > 0:
        from motif_rust.train_systems_tasks import TRAIN_SYSTEMS_TASKS

        sys_dev_tasks = list(TRAIN_SYSTEMS_TASKS[-args.systems_dev_count :])
        sys_dev_ids = {t.task_id for t in sys_dev_tasks}
        print(
            f"[sft] Zero-leakage Systems dev split: {len(sys_dev_tasks)} tasks held out from SFT repair data "
            f"({sorted(sys_dev_ids)[:3]}...).",
            flush=True,
        )
    if args.eval_every_steps > 0:
        dev_tasks = load_multiple_e_humaneval_rs(offset=args.dev_offset, limit=args.dev_limit)
        print(
            f"[sft] Loaded {len(dev_tasks)} disjoint dev tasks (MultiPL-E [{args.dev_offset}..{args.dev_offset + len(dev_tasks) - 1}]); "
            "MultiPL-E [0..29] + 21 Cairn Systems remain 100% blind held-out.",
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
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)

    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        if hasattr(base_model, "config"):
            base_model.config.use_cache = False

    if args.load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model)

    if args.init_adapter:
        import tarfile

        init_p = Path(args.init_adapter)
        if init_p.is_file() and (init_p.name.endswith(".tar.gz") or init_p.name.endswith(".tgz")):
            ext_dir = Path("/tmp/cairn_sft_init_adapter")
            if ext_dir.exists():
                shutil.rmtree(ext_dir)
            ext_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(init_p, "r:gz") as tf:
                tf.extractall(ext_dir)
            if (ext_dir / "adapter_config.json").exists():
                init_dir = str(ext_dir)
            else:
                init_dir = next(str(c) for c in ext_dir.iterdir() if c.is_dir() and (c / "adapter_config.json").exists())
        else:
            init_dir = str(init_p)
        print(f"[sft] Warm-starting LoRA from existing adapter: {init_dir}", flush=True)
        model = PeftModel.from_pretrained(base_model, init_dir, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )
        model = get_peft_model(base_model, peft_cfg)
    trainable = []
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.float()
            trainable.append(param)

    model.print_trainable_parameters()
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    warmup = max(10, int(0.08 * args.max_steps))

    def lr_for_step(s: int) -> float:
        if s <= warmup:
            return args.lr * s / warmup
        prog = (s - warmup) / max(1, args.max_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    eval_history: list[dict[str, Any]] = []
    saved_ckpts: list[tuple[float, float, int, Path]] = []

    def _eval_combined_dev(m: Any) -> dict[str, float]:
        res = evaluate_dev_pass_at_1(m, tok, dev_tasks)
        if sys_dev_tasks:
            # Evaluate zero-leakage Systems dev slice with clippy!
            s_comp = 0
            s_pass = 0
            was_tr = m.training
            prev_c = getattr(getattr(m, "config", None), "use_cache", None)
            m.eval()
            if hasattr(m, "config"):
                m.config.use_cache = True
            d_dev = next(m.parameters()).device
            eos_set = collect_eos_ids(tok, m)
            p_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            from motif_rust.verifier import stitch_standalone_rust

            for stask in sys_dev_tasks:
                msgs = [
                    {"role": "system", "content": DEV_SYSTEM_PROMPT},
                    {"role": "user", "content": stask.format_user_prompt()},
                ]
                try:
                    ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(ps, return_tensors="pt", add_special_tokens=False)
                inp = enc["input_ids"].to(d_dev)
                am = enc.get("attention_mask")
                gkw: dict[str, Any] = {
                    "input_ids": inp,
                    "max_new_tokens": 768,
                    "do_sample": False,
                    "pad_token_id": p_id,
                    "use_cache": True,
                }
                if am is not None:
                    gkw["attention_mask"] = am.to(d_dev)
                with torch.no_grad():
                    out_g = m.generate(**gkw)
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
            if hasattr(m, "config") and prev_c is not None:
                m.config.use_cache = prev_c
            if was_tr:
                m.train()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ns = max(len(sys_dev_tasks), 1)
            res["sys_dev_n"] = len(sys_dev_tasks)
            res["sys_dev_compile_pct"] = round(100.0 * s_comp / ns, 2)
            res["sys_dev_pass_pct"] = round(100.0 * s_pass / ns, 2)
            res["combined_dev_score"] = round(0.5 * res["dev_pass_pct"] + 0.5 * res["sys_dev_pass_pct"], 2)
        else:
            res["combined_dev_score"] = res["dev_pass_pct"]
        return res

    if dev_tasks:
        base_dev = _eval_combined_dev(model)
        base_dev["step"] = 0
        step0_ckpt = out_dir / "adapter_step_0000"
        model.save_pretrained(step0_ckpt)
        tok.save_pretrained(step0_ckpt)
        base_dev["checkpoint"] = step0_ckpt.name
        eval_history.append(base_dev)
        saved_ckpts.append((base_dev["combined_dev_score"], base_dev["dev_compile_pct"], 0, step0_ckpt))
        print(
            f"[dev step 0000] me_pass={base_dev['dev_pass_pct']:.1f}% comp={base_dev['dev_compile_pct']:.1f}% "
            f"sys_pass={base_dev.get('sys_dev_pass_pct', 0.0):.1f}% sys_comp={base_dev.get('sys_dev_compile_pct', 0.0):.1f}% "
            f"comb={base_dev['combined_dev_score']:.1f}% ({base_dev['dev_eval_sec']:.1f}s)",
            flush=True,
        )

    base_stream = stream_strandset_sft_pairs(max_samples=args.max_samples, seed=args.seed)
    repair_items: list[dict[str, Any]] = []
    if args.repair_jsonl and Path(args.repair_jsonl).exists():
        raw_rep = [
            json.loads(ln)
            for ln in Path(args.repair_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        repair_items = [r for r in raw_rep if r.get("task_id") not in sys_dev_ids]
        print(
            f"[sft] Loaded {len(repair_items)}/{len(raw_rep)} zero-leakage v2 Systems repair trajectories "
            f"from {args.repair_jsonl} (excluded {len(raw_rep) - len(repair_items)} dev-split items)",
            flush=True,
        )

    def _interleaved_stream():
        r_idx = 0
        count = 0
        for item in base_stream:
            yield item
            count += 1
            if repair_items and args.repair_every > 0 and count % args.repair_every == 0:
                yield repair_items[r_idx % len(repair_items)]
                r_idx += 1

    stream = _interleaved_stream()
    metrics_path = out_dir / "sft_metrics.jsonl"
    model.train()
    t0 = time.perf_counter()
    step = 0
    micro = 0
    acc_loss = 0.0
    seen_samples = 0
    opt.zero_grad(set_to_none=True)

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for item in stream:
            enc = encode_sft_sample(tok, item, args.max_seq_len)
            if enc is None:
                continue
            seen_samples += 1
            ids, labels = enc
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            lbl = torch.tensor([labels], dtype=torch.long, device=dev)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=inp, labels=lbl)
            else:
                out = model(input_ids=inp, labels=lbl)
            loss = out.loss / args.grad_accum
            loss.backward()
            acc_loss += float(loss.detach().item())
            micro += 1

            if micro >= args.grad_accum:
                step += 1
                cur_lr = lr_for_step(step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                rec = {
                    "step": step,
                    "samples_seen": seen_samples,
                    "loss": round(acc_loss, 4),
                    "lr": round(cur_lr, 7),
                    "grad_norm": round(gnorm, 4),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                }
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                if step == 1 or step % 10 == 0 or step == args.max_steps:
                    print(
                        f"[sft {step:04d}/{args.max_steps:04d}] loss={rec['loss']:.4f} "
                        f"lr={rec['lr']:.2e} gnorm={rec['grad_norm']:.3f} samples={seen_samples} t={rec['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                acc_loss = 0.0
                micro = 0

                should_eval = dev_tasks and (
                    (args.eval_every_steps > 0 and step % args.eval_every_steps == 0) or step == args.max_steps
                )
                if should_eval:
                    step_ckpt = out_dir / f"adapter_step_{step:04d}"
                    model.save_pretrained(step_ckpt)
                    tok.save_pretrained(step_ckpt)
                    dev_res = _eval_combined_dev(model)
                    dev_res["step"] = step
                    dev_res["checkpoint"] = step_ckpt.name
                    eval_history.append(dev_res)
                    saved_ckpts.append(
                        (dev_res["combined_dev_score"], dev_res["dev_compile_pct"], step, step_ckpt)
                    )
                    (out_dir / "sft_eval_history.json").write_text(
                        json.dumps(eval_history, indent=2), encoding="utf-8"
                    )
                    print(
                        f"[dev step {step:04d}] me_pass={dev_res['dev_pass_pct']:.1f}% comp={dev_res['dev_compile_pct']:.1f}% "
                        f"sys_pass={dev_res.get('sys_dev_pass_pct', 0.0):.1f}% sys_comp={dev_res.get('sys_dev_compile_pct', 0.0):.1f}% "
                        f"comb={dev_res['combined_dev_score']:.1f}%",
                        flush=True,
                    )

                if step >= args.max_steps:
                    break

    if step == 0:
        raise RuntimeError(f"SFT completed 0 optimizer steps (seen_samples={seen_samples})! Check dataset stream.")

    final_ckpt = out_dir / "adapter_final"
    if saved_ckpts:
        saved_ckpts.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        winner_pass, winner_comp, winner_step, winner_dir = saved_ckpts[0]
        print(
            f"[select] Best single SFT checkpoint: {winner_dir.name} "
            f"(dev_pass@1={winner_pass:.1f}%, dev_comp={winner_comp:.1f}%)",
            flush=True,
        )
        chosen_dir = winner_dir

        if args.merge_top_k >= 2 and len(saved_ckpts) >= 2:
            top_dirs = [c[3] for c in saved_ckpts[: args.merge_top_k]]
            merged_dir = out_dir / f"adapter_merged_top{len(top_dirs)}"
            average_lora_checkpoints(top_dirs, merged_dir)
            print(f"[merge] Averaged top-{len(top_dirs)} Pass@1 LoRA checkpoints -> {merged_dir.name}", flush=True)
            # Cleanly unload training LoRA before attaching merged LoRA (avoids duplicate PEFT config warning)
            if hasattr(model, "unload"):
                base_model = model.unload()
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            merged_model = PeftModel.from_pretrained(base_model, str(merged_dir))
            merged_dev = _eval_combined_dev(merged_model)
            merged_dev["step"] = -1
            merged_dev["checkpoint"] = merged_dir.name
            eval_history.append(merged_dev)
            (out_dir / "sft_eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
            print(
                f"[dev merged] me_pass={merged_dev['dev_pass_pct']:.1f}% sys_pass={merged_dev.get('sys_dev_pass_pct', 0.0):.1f}% "
                f"comb={merged_dev['combined_dev_score']:.1f}%",
                flush=True,
            )
            if (merged_dev["combined_dev_score"], merged_dev["dev_compile_pct"]) >= (winner_pass, winner_comp):
                print("[select] Merged top-K LoRA matched/beat best single checkpoint -> selecting merged!", flush=True)
                chosen_dir = merged_dir
            del merged_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if final_ckpt.exists():
            shutil.rmtree(final_ckpt)
        shutil.copytree(chosen_dir, final_ckpt)
        (out_dir / "selected_checkpoint.json").write_text(
            json.dumps({"selected": chosen_dir.name, "history": eval_history}, indent=2),
            encoding="utf-8",
        )
    else:
        model.save_pretrained(final_ckpt)
        tok.save_pretrained(final_ckpt)

    print(f"[done] Final Motif-Rust SFT LoRA adapter ready at {final_ckpt}", flush=True)

    # Free training memory before optional blind final evaluation
    try:
        del base_model
    except Exception:
        pass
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
            f"{args.model.split('/')[-1]}+sft_strandset",
            "--adapter-path",
            str(final_ckpt),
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
