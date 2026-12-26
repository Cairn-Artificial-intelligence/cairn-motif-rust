#!/usr/bin/env python3
"""Evaluate local GGUF models on official `SYSUSELab/RustEvo2` (API-Evolution Benchmark)
using `llama-server.exe` + real local `rustc --test --edition=2021`.

Reports Raw Pass@1, Compile@1, Borrow-Checker Err%, Type/Trait Err%, optional 1-turn
compiler-feedback self-repair (`Pass@1+R1`), Peak Dedicated VRAM, Windows Shared Δ, and
exports `cairn.trace.v1` JSONL traces.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from local_bench_rtx3050m import (  # noqa: E402
    PeakGpuMemoryMonitor,
    SYSTEM_PROMPT,
    _chat_completion,
    _find_free_port,
    _resolve_llama_server,
    _wait_for_server_health,
    build_cairn_trace_record,
    build_llama_server_cmd,
    query_gpu_memory_mib,
)
from motif_rust.rustevo2 import load_rustevo2_tasks, verify_rustevo2_candidate  # noqa: E402


NEUTRAL_SYSTEM_PROMPT = (
    "You are a Rust systems programmer. Write clean, idiomatic, safe Rust 2021 code using only "
    "the standard library (no `unsafe`, no `fn main()`). Output your final code inside a single "
    "```rust code block."
)


def main() -> int:
    p = argparse.ArgumentParser(description="Local RTX 3050m Evaluation on SYSUSELab/RustEvo2")
    p.add_argument("--llama-bin", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--quant-label", default="Q6_K")
    p.add_argument("--model-org", default="CairnLab")
    p.add_argument("--model-name", default="motif-rust-3b")
    p.add_argument("--reasoning-off", action="store_true")
    p.add_argument("--device-name", default="NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--repair-turns", type=int, default=1)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--kv-type", default="q8_0")
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--cache-json", default="artifacts/cache/rustevo2.json")
    p.add_argument("--out-dir", default="runs/rustevo2_rtx3050m")
    args = p.parse_args()

    repo_root = SCRIPT_DIR.parent
    llama_server = _resolve_llama_server(Path(args.llama_bin))
    gguf_path = Path(args.gguf)
    cache_path = repo_root / args.cache_json
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rustevo2] Loading & verifying {args.limit} solvable std RustEvo2 tasks on host rustc...", flush=True)
    tasks = load_rustevo2_tasks(cache_path=cache_path, limit=args.limit, verify_refs=True)
    print(f"[rustevo2] Ready: {len(tasks)} verified tasks (task_idx {tasks[0].task_idx}..{tasks[-1].task_idx})", flush=True)

    port = _find_free_port()
    cmd = build_llama_server_cmd(
        llama_server,
        gguf_path,
        port=port,
        context=args.context,
        kv_type=args.kv_type,
        flash_attn=True,
        ngl=99,
        ngram_spec=False,
        reasoning_off=args.reasoning_off,
    )
    mon = PeakGpuMemoryMonitor(interval_sec=0.5)
    mon.start()
    server_log = out_dir / f"llama_server_{args.quant_label.lower()}.log"
    log_fh = server_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_fh, text=True)

    full_model_id = f"{args.model_org}/{args.model_name}"
    sys_prompt = SYSTEM_PROMPT if args.model_org == "CairnLab" else NEUTRAL_SYSTEM_PROMPT

    rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    try:
        if not _wait_for_server_health(port, proc, timeout_sec=90.0):
            raise RuntimeError("llama-server failed to start for RustEvo2 eval")

        exp_id = f"{args.model_name}-{args.quant_label.lower()}-rustevo2"
        for idx, task in enumerate(tasks, 1):
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.format_instruct_prompt()},
            ]
            out = _chat_completion(
                port,
                msgs,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=2027,
                disable_thinking=args.reasoning_off,
            )
            ver = verify_rustevo2_candidate(task, out["content"])
            reasoning_chars = int(out.get("reasoning_chars") or 0)

            passed_r1 = ver.passed_tests
            repaired = False
            if args.repair_turns > 0 and not ver.passed_tests and (ver.compiler_feedback or ver.runtime_stderr):
                fb = ver.compiler_feedback or ver.runtime_stderr
                rep_msgs = msgs + [
                    {"role": "assistant", "content": out["content"]},
                    {
                        "role": "user",
                        "content": (
                            "Your Rust implementation failed `rustc --test` with:\n"
                            f"```\n{fb[:1100]}\n```\n"
                            "Fix the exact error and return the complete corrected Rust function in a single ```rust block."
                        ),
                    },
                ]
                out2 = _chat_completion(
                    port,
                    rep_msgs,
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    seed=2027,
                    disable_thinking=args.reasoning_off,
                )
                reasoning_chars += int(out2.get("reasoning_chars") or 0)
                ver2 = verify_rustevo2_candidate(task, out2["content"])
                passed_r1 = ver2.passed_tests
                repaired = ver2.passed_tests

            snap = query_gpu_memory_mib()
            rows.append(
                {
                    "task_id": task.task_id,
                    "task_idx": task.task_idx,
                    "compiled": ver.compiled,
                    "passed": ver.passed_tests,
                    "passed_r1": passed_r1,
                    "repaired": repaired,
                    "borrow_checker_error": ver.borrow_checker_error,
                    "type_trait_error": ver.type_trait_error,
                    "error_codes": ver.error_codes,
                    "failure_mode": ver.failure_mode,
                    "tokens": out["generated_tokens"],
                    "decode_tps": out["decode_tps"],
                    "reasoning_chars": reasoning_chars,
                }
            )
            traces.append(
                build_cairn_trace_record(
                    experiment_id=exp_id,
                    model=full_model_id,
                    quantization=args.quant_label,
                    device=args.device_name,
                    task_id=f"rustevo2/{task.task_id}",
                    compiled=ver.compiled,
                    passed=ver.passed_tests,
                    generated_tokens=out["generated_tokens"],
                    decode_tps=float(out["decode_tps"] or 0.0),
                    dedicated_vram_mib=snap["dedicated_mib"],
                    shared_gpu_mib=snap["shared_mib"],
                    failure_mode=ver.failure_mode,
                    true_full_gpu=(snap["shared_mib"] - mon.baseline["shared_mib"]) < 128.0,
                )
            )
            print(
                f"  [{idx:02d}/{len(tasks):02d}] {task.task_id} | {ver.failure_mode:18s} "
                f"| R1={'PASS' if passed_r1 else 'fail':4s} | toks={out['generated_tokens']:3d} "
                f"| {out['decode_tps'] or 0.0:5.1f} tok/s",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)
        log_fh.close()
        mem = mon.stop()

    n = max(len(rows), 1)
    summary = {
        "benchmark": "SYSUSELab/RustEvo2 (verified stdlib subset)",
        "model": full_model_id,
        "quantization": args.quant_label,
        "reasoning_off": bool(args.reasoning_off),
        "n": len(rows),
        "compile_at_1_pct": round(100.0 * sum(r["compiled"] for r in rows) / n, 2),
        "pass_at_1_pct": round(100.0 * sum(r["passed"] for r in rows) / n, 2),
        "pass_at_1_repair_pct": round(100.0 * sum(r["passed_r1"] for r in rows) / n, 2),
        "borrow_checker_err_pct": round(100.0 * sum(r["borrow_checker_error"] for r in rows) / n, 2),
        "type_trait_err_pct": round(100.0 * sum(r["type_trait_error"] for r in rows) / n, 2),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
        "mean_decode_tps": round(sum(float(r["decode_tps"] or 0.0) for r in rows) / n, 2),
        "total_reasoning_chars": sum(int(r.get("reasoning_chars") or 0) for r in rows),
        "memory": mem,
    }
    tag = args.quant_label.lower()
    (out_dir / f"rustevo2_{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / f"rustevo2_{tag}_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / f"cairn_trace_rustevo2_{tag}.jsonl").open("w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print("\n=== RustEvo2 Summary ===", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
