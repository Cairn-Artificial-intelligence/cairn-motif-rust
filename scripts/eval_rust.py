#!/usr/bin/env python3
"""Cairn AI Motif-Rust Benchmark Runner (MultiPL-E humaneval-rs + Cairn Systems Suite).

Evaluates compact local-ready models (1.5B-4B) with real `clippy-driver`/`rustc` execution,
measuring Compile@1, Pass@1, ClippyClean@1, Borrow-Checker Error Rate, Anti-Cheat Clean %,
Token Entropy, and optional 1-turn compiler-feedback self-repair (Pass@1+R1).
"""

from __future__ import annotations

import argparse
import gc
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

from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs  # noqa: E402
from motif_rust.tasks import RustSystemsTask, select_systems_tasks  # noqa: E402
from motif_rust.verifier import (  # noqa: E402
    RustVerificationResult,
    stitch_multiple_e_rust,
    stitch_standalone_rust,
    verify_rust_source,
)

SYSTEM_PROMPT = (
    "You are Motif-Rust, an expert Rust systems programmer. Write clean, idiomatic, safe Rust 2021 "
    "code using only the standard library (no `unsafe`, no `fn main()`). Output your final code inside "
    "a single ```rust code block."
)


def _compute_chunk_entropy(logits_chunk: Any, token_ids: list[int]) -> list[float]:
    import torch

    f = logits_chunk.float()
    log_probs = torch.log_softmax(f, dim=-1)
    probs = torch.exp(log_probs)
    ent = -(probs * log_probs).sum(dim=-1)
    return [float(x) for x in ent.detach().cpu().tolist()][: len(token_ids)]


def _render_messages(tokenizer: Any, messages: list[dict[str, str]], mode: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=(mode == "thinking"),
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    parts = [f"{m['role'].upper()}:\n{m['content']}\n" for m in messages]
    parts.append("ASSISTANT:\n")
    return "\n".join(parts)


def load_model_and_tokenizer(
    model_id: str,
    *,
    adapter_path: str | None = None,
    load_in_4bit: bool = False,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=token)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    native_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    # Gemma 4 overflows FP16 on Turing T4 -> use 4-bit NF4 + fp32 compute on non-bf16 GPUs
    is_gemma4 = "gemma-4" in model_id.lower() or "gemma4" in model_id.lower()
    use_4bit = load_in_4bit or (is_gemma4 and torch.cuda.is_available() and not native_bf16)

    # Nanbeige Looped Transformer loops layers 0..21 twice; keeping it on a single >=13 GB GPU
    # avoids cross-GPU cache/mask device mismatches and PCIe overhead during loop 2.
    is_nanbeige = "nanbeige" in model_id.lower()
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
    if use_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if native_bf16 else (torch.float32 if is_gemma4 else torch.float16)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16 if native_bf16 else torch.float16

    print(f"=== Loading {model_id} (4bit={use_4bit}, bf16={native_bf16}, adapter={adapter_path}) ===", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if not use_4bit and hasattr(model, "merge_and_unload"):
            print("[eval] Merging LoRA adapter into base weights for full native decode speed...", flush=True)
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def generate_with_entropy(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, int, float, float, float]:
    import torch

    prompt_str = _render_messages(tokenizer, messages, mode)
    dev = next(model.parameters()).device
    enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(dev)
    attn_mask = enc.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(dev)

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
        "use_cache": True,
    }
    if attn_mask is not None:
        gen_kwargs["attention_mask"] = attn_mask
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    t0 = time.perf_counter()
    with torch.no_grad():
        try:
            out = model.generate(output_logits=True, **gen_kwargs)
            step_logits = out.logits
        except TypeError:
            out = model.generate(output_scores=True, **gen_kwargs)
            step_logits = out.scores
    gen_sec = max(time.perf_counter() - t0, 1e-6)

    gen_ids = out.sequences[0, input_ids.shape[1] :].detach().cpu().tolist()
    eos_ids: set[int] = set()
    for candidate in (
        tokenizer.eos_token_id,
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate if x is not None)
    if eos_ids:
        for i, tok_id in enumerate(gen_ids):
            if tok_id in eos_ids:
                gen_ids = gen_ids[:i]
                break
    t_len = min(len(gen_ids), len(step_logits))
    gen_ids = gen_ids[:t_len]

    entropies: list[float] = []
    for start in range(0, t_len, 64):
        end = min(t_len, start + 64)
        chunk = torch.cat([step_logits[i] for i in range(start, end)], dim=0)
        entropies.extend(_compute_chunk_entropy(chunk, gen_ids[start:end]))
        del chunk
    del out, step_logits

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    mean_h = sum(entropies) / max(len(entropies), 1)
    sorted_h = sorted(entropies)
    p80_h = sorted_h[min(len(sorted_h) - 1, int(0.80 * len(sorted_h)))] if sorted_h else 0.0
    tok_per_s = len(gen_ids) / gen_sec
    return text, len(gen_ids), mean_h, p80_h, tok_per_s


def _verify_task(
    task: RustSystemsTask | MultiPLERustTask,
    raw_response: str,
    *,
    use_clippy: bool,
    total_tokens: int,
) -> RustVerificationResult:
    if isinstance(task, MultiPLERustTask):
        full_src, ext = stitch_multiple_e_rust(task.prompt, raw_response, task.tests)
        # MultiPL-E prompts occasionally contain legacy Rust idioms -> don't penalize prompt's clippy warnings
        return verify_rust_source(
            task_id=task.task_id,
            full_source=full_src,
            extracted_code=ext,
            use_clippy=False,
            total_tokens=total_tokens,
        )
    full_src, ext = stitch_standalone_rust(raw_response, task.test_harness)
    return verify_rust_source(
        task_id=task.task_id,
        full_source=full_src,
        extracted_code=ext,
        use_clippy=use_clippy,
        total_tokens=total_tokens,
    )


def evaluate_model(
    model_id: str,
    *,
    model_alias: str | None,
    adapter_path: str | None,
    load_in_4bit: bool,
    suite: str,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    limit: int | None,
    repair_turns: int,
    use_clippy: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks: list[tuple[str, RustSystemsTask | MultiPLERustTask]] = []
    if suite in {"systems", "both"}:
        for t in select_systems_tasks(limit=limit if suite == "systems" else None):
            tasks.append(("cairn_systems", t))
    if suite in {"multiple_e", "both"}:
        for t in load_multiple_e_humaneval_rs(limit=limit):
            tasks.append(("multiple_e_humaneval_rs", t))

    model, tok = load_model_and_tokenizer(model_id, adapter_path=adapter_path, load_in_4bit=load_in_4bit)
    alias = model_alias or model_id.split("/")[-1]
    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    print(
        f"\n--- Evaluating {alias} | suite={suite} ({len(tasks)} tasks) | mode={mode} "
        f"| max_new_tokens={max_new_tokens} | repair_turns={repair_turns} ---",
        flush=True,
    )

    for idx, (suite_name, task) in enumerate(tasks, 1):
        user_msg = (
            task.format_instruct_prompt() if isinstance(task, MultiPLERustTask) else task.format_user_prompt()
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        raw, n_toks, mean_h, p80_h, tps = generate_with_entropy(
            model,
            tok,
            messages,
            mode=mode,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        ver = _verify_task(task, raw, use_clippy=use_clippy, total_tokens=n_toks)
        passed_after_repair = ver.passed_tests
        repaired = False
        repair_mode = ver.failure_mode

        if repair_turns > 0 and not ver.passed_tests and (ver.compiler_feedback or ver.runtime_stderr):
            feedback = ver.compiler_feedback or ver.runtime_stderr
            repair_msgs = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your Rust code failed verification with this compiler/test output:\n"
                        f"```\n{feedback[:1200]}\n```\n"
                        "Fix the issue and return the corrected complete Rust solution in a single ```rust block."
                    ),
                },
            ]
            raw2, n_toks2, _, _, _ = generate_with_entropy(
                model,
                tok,
                repair_msgs,
                mode=mode,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            ver2 = _verify_task(task, raw2, use_clippy=use_clippy, total_tokens=n_toks2)
            passed_after_repair = ver2.passed_tests
            repaired = ver2.passed_tests
            repair_mode = ver2.failure_mode

        category = task.category if isinstance(task, RustSystemsTask) else "humaneval_rs"
        row = {
            "model": alias,
            "model_id": model_id,
            "suite": suite_name,
            "task_id": task.task_id,
            "category": category,
            "mode": mode,
            "compiled": ver.compiled,
            "passed": ver.passed_tests,
            "passed_with_repair": passed_after_repair,
            "repaired": repaired,
            "clippy_clean": ver.clippy_clean,
            "anti_cheat_clean": ver.anti_cheat_clean,
            "borrow_checker_error": ver.borrow_checker_error,
            "type_trait_error": ver.type_trait_error,
            "error_codes": ",".join(ver.error_codes),
            "failure_mode": ver.failure_mode,
            "repair_failure_mode": repair_mode,
            "shaped_reward": ver.shaped_reward,
            "tokens": n_toks,
            "tok_per_s": round(tps, 2),
            "mean_entropy": round(mean_h, 4),
            "p80_entropy": round(p80_h, 4),
            "compile_ms": ver.compile_ms,
        }
        rows.append(row)
        tag = "PASS" if ver.passed_tests else ("PASS+R1" if repaired else ver.failure_mode)
        print(
            f"  [{idx:03d}/{len(tasks):03d}] {task.task_id:<32s} | {tag:<20s} "
            f"| comp={int(ver.compiled)} clippy={int(ver.clippy_clean)} "
            f"| toks={n_toks:4d} ({tps:5.1f}/s) | H={mean_h:.3f} | errs={ver.error_codes[:2]}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    n = max(len(rows), 1)
    by_suite: dict[str, dict[str, Any]] = {}
    for s_name in sorted({r["suite"] for r in rows}):
        sub = [r for r in rows if r["suite"] == s_name]
        sn = max(len(sub), 1)
        by_suite[s_name] = {
            "n": len(sub),
            "compile_at_1_pct": round(100.0 * sum(r["compiled"] for r in sub) / sn, 2),
            "pass_at_1_pct": round(100.0 * sum(r["passed"] for r in sub) / sn, 2),
            "pass_at_1_repair_pct": round(100.0 * sum(r["passed_with_repair"] for r in sub) / sn, 2),
            "clippy_clean_pct": round(100.0 * sum(r["clippy_clean"] for r in sub) / sn, 2),
            "borrow_checker_err_pct": round(100.0 * sum(r["borrow_checker_error"] for r in sub) / sn, 2),
            "type_trait_err_pct": round(100.0 * sum(r["type_trait_error"] for r in sub) / sn, 2),
            "mean_tokens": round(sum(r["tokens"] for r in sub) / sn, 1),
            "mean_tok_per_s": round(sum(r["tok_per_s"] for r in sub) / sn, 1),
            "mean_entropy": round(sum(r["mean_entropy"] for r in sub) / sn, 4),
        }

    summary = {
        "model": alias,
        "model_id": model_id,
        "mode": mode,
        "adapter_path": adapter_path,
        "n_total": len(rows),
        "elapsed_sec": elapsed,
        "compile_at_1_pct": round(100.0 * sum(r["compiled"] for r in rows) / n, 2),
        "pass_at_1_pct": round(100.0 * sum(r["passed"] for r in rows) / n, 2),
        "pass_at_1_repair_pct": round(100.0 * sum(r["passed_with_repair"] for r in rows) / n, 2),
        "clippy_clean_pct": round(100.0 * sum(r["clippy_clean"] for r in rows) / n, 2),
        "borrow_checker_err_pct": round(100.0 * sum(r["borrow_checker_error"] for r in rows) / n, 2),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
        "mean_entropy": round(sum(r["mean_entropy"] for r in rows) / n, 4),
        "by_suite": by_suite,
    }
    return summary, rows


def main() -> int:
    p = argparse.ArgumentParser(description="Cairn Motif-Rust Evaluation Runner")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--model-alias", default=None)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--suite", choices=["systems", "multiple_e", "both"], default="both")
    p.add_argument("--modes", nargs="+", default=["non_thinking"])
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--limit", type=int, default=None, help="Limit tasks (applies to multiple_e when suite=both)")
    p.add_argument("--repair-turns", type=int, default=0, help="Compiler-feedback self-repair turns (0 or 1)")
    p.add_argument("--no-clippy", action="store_true")
    p.add_argument("--out-dir", default="runs/rust_eval")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for m in args.models:
        for mode in args.modes:
            try:
                summary, rows = evaluate_model(
                    m,
                    model_alias=args.model_alias if len(args.models) == 1 else None,
                    adapter_path=args.adapter_path if len(args.models) == 1 else None,
                    load_in_4bit=args.load_in_4bit,
                    suite=args.suite,
                    mode=mode,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    limit=args.limit,
                    repair_turns=args.repair_turns,
                    use_clippy=not args.no_clippy,
                )
            except Exception as exc:
                import traceback

                tb = traceback.format_exc()
                print(f"[ERROR] Model `{m}` (mode={mode}) failed: {exc}\n{tb}", file=sys.stderr, flush=True)
                errors.append({"model_id": m, "mode": mode, "error": str(exc), "traceback": tb})
                (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
                continue
            all_summaries.append(summary)
            all_rows.extend(rows)
            # Incremental checkpoint after every completed model so partial runs are never lost
            (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
            (out_dir / "traces.jsonl").write_text(
                "\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8"
            )

    if not all_summaries and errors:
        raise RuntimeError(f"All models failed evaluation: {[e['model_id'] for e in errors]}")

    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(all_rows), out_dir / "traces.parquet")
    except Exception as exc:
        (out_dir / "traces.jsonl").write_text(
            "\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8"
        )
        print(f"[warn] Parquet write skipped ({exc}); wrote traces.jsonl", flush=True)

    # Print crisp Markdown summary table
    lines = [
        "| Model | Mode | Suite | N | Compile@1 | Pass@1 | Pass@1+R1 | ClippyClean | BC Err% | Mean Toks | Mean H |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in all_summaries:
        for s_name, st in s["by_suite"].items():
            lines.append(
                f"| `{s['model']}` | `{s['mode']}` | `{s_name}` | {st['n']} "
                f"| {st['compile_at_1_pct']:.1f}% | **{st['pass_at_1_pct']:.1f}%** "
                f"| {st['pass_at_1_repair_pct']:.1f}% | {st['clippy_clean_pct']:.1f}% "
                f"| {st['borrow_checker_err_pct']:.1f}% | {st['mean_tokens']:.1f} | {st['mean_entropy']:.3f} |"
            )
    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n=== Cairn Motif-Rust Evaluation Summary ===\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
