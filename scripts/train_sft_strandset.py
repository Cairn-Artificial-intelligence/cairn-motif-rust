#!/usr/bin/env python3
"""Stage A — Curated Streaming SFT on Fortytwo-Network/Strandset-Rust-v1 (Apache 2.0).

Trains LoRA adapters (`r=32, alpha=64, target_modules="all-linear"`) strictly on high-signal
Rust engineering tasks (`code_generation`, `bug_detection`, `code_review`, `code_refactoring`,
`code_optimization`), masking prompt tokens so loss computes ONLY on the Rust assistant response.
Engineered for single T4 (15 GB) or Kaggle 2xT4 (32 GB) with FP32 master LoRA weights.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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

from motif_rust.datasets import stream_strandset_sft_pairs  # noqa: E402


def encode_sft_sample(tokenizer: Any, item: dict[str, str], max_seq_len: int) -> tuple[list[int], list[int]] | None:
    prompt_msgs = [
        {"role": "system", "content": item["system"]},
        {"role": "user", "content": item["user"]},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": item["assistant"]}]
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
    f_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(f_ids) <= len(p_ids) + 8 or len(f_ids) > max_seq_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return f_ids, labels


def main() -> int:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description="Motif-Rust Stage A SFT on Strandset-Rust-v1")
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", default="runs/sft_strandset")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--max-samples", type=int, default=4000)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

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

    stream = stream_strandset_sft_pairs(max_samples=args.max_samples, seed=args.seed)
    metrics_path = out_dir / "sft_metrics.jsonl"
    model.train()
    t0 = time.perf_counter()
    step = 0
    micro = 0
    acc_loss = 0.0
    opt.zero_grad(set_to_none=True)

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for item in stream:
            enc = encode_sft_sample(tok, item, args.max_seq_len)
            if enc is None:
                continue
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
                        f"lr={rec['lr']:.2e} gnorm={rec['grad_norm']:.3f} t={rec['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                acc_loss = 0.0
                micro = 0
                if step >= args.max_steps:
                    break

    ckpt = out_dir / "adapter_final"
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    print(f"[done] Saved Motif-Rust SFT LoRA adapter to {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
