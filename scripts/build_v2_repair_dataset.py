#!/usr/bin/env python3
"""Motif-Rust v2 Verified Compiler/Test-Panic Repair Trajectory Builder.

Runs `Motif-Rust-3B` (via local `llama-server.exe` on RTX 3050m) across all 40 DISJOINT
`TRAIN_SYSTEMS_TASKS` (ZERO overlap with the 21 blind `RUST_SYSTEMS_TASKS`), compiles & executes
each attempt with real `rustc + clippy-driver`, and emits a verified JSONL dataset combining:
1. Real model failure -> exact compiler/assertion-panic stderr -> verified 0-warning reference fix
2. Direct 1-shot verified 0-warning Systems Rust reference solutions

Ready to pass via `--repair-jsonl data/v2_systems_repair.jsonl` into `train_sft_strandset.py`
for Motif-Rust-3B v2!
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
    SYSTEM_PROMPT,
    _chat_completion,
    _find_free_port,
    _resolve_llama_server,
    _wait_for_server_health,
    build_llama_server_cmd,
)
from motif_rust.train_systems_tasks import TRAIN_SYSTEMS_TASKS  # noqa: E402
from motif_rust.verifier import stitch_standalone_rust, verify_rust_source  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Mine verified v2 Rust Systems repair trajectories locally on RTX 3050m")
    p.add_argument("--llama-bin", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--out-jsonl", default="data/v2_systems_repair.jsonl")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--kv-type", default="q8_0")
    p.add_argument("--max-tokens", type=int, default=1024)
    args = p.parse_args()

    repo_root = SCRIPT_DIR.parent
    out_path = repo_root / args.out_jsonl
    out_path.parent.mkdir(parents=True, exist_ok=True)
    llama_server = _resolve_llama_server(Path(args.llama_bin))

    port = _find_free_port()
    cmd = build_llama_server_cmd(
        llama_server,
        Path(args.gguf),
        port=port,
        context=args.context,
        kv_type=args.kv_type,
        flash_attn=True,
        ngl=99,
        ngram_spec=False,
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)

    records: list[dict[str, Any]] = []
    stats = {"total_tasks": len(TRAIN_SYSTEMS_TASKS), "already_passed": 0, "mined_repairs": 0, "direct_refs": 0}
    try:
        if not _wait_for_server_health(port, proc, timeout_sec=90.0):
            raise RuntimeError("llama-server failed to start while mining v2 repair dataset")

        for idx, task in enumerate(TRAIN_SYSTEMS_TASKS, 1):
            user_prompt = task.format_user_prompt()
            ref_answer = f"```rust\n{task.reference_solution.strip()}\n```"

            # Always include direct verified 1-shot reference (0 warnings verified by pytest)
            records.append(
                {
                    "task_id": task.task_id,
                    "kind": "systems_direct_verified",
                    "category": task.category,
                    "prompt": user_prompt,
                    "response": ref_answer,
                }
            )
            stats["direct_refs"] += 1

            # Probe local model to mine real compiler / assertion-panic failures
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            out = _chat_completion(port, msgs, max_tokens=args.max_tokens, temperature=0.0, seed=2027)
            full_src, ext = stitch_standalone_rust(out["content"], task.test_harness)
            ver = verify_rust_source(
                task_id=task.task_id,
                full_source=full_src,
                extracted_code=ext,
                use_clippy=True,
                total_tokens=out["generated_tokens"],
            )
            if ver.passed_tests and ver.clippy_clean:
                stats["already_passed"] += 1
                print(f"  [{idx:02d}/{len(TRAIN_SYSTEMS_TASKS):02d}] {task.task_id:36s} | ALREADY PASS (0 warn)", flush=True)
                continue

            feedback = ver.compiler_feedback or ver.runtime_stderr or f"Failure mode: {ver.failure_mode}"
            repair_prompt = (
                f"{user_prompt}\n\n"
                f"Previous attempt failed verification (`{ver.failure_mode}`):\n"
                f"```rust\n{ext[:2200]}\n```\n\n"
                f"Exact `rustc`/`clippy`/test diagnostic:\n"
                f"```\n{feedback[:1200]}\n```\n\n"
                "Fix all compiler, borrow-checker, clippy, and unit-test assertion errors and return the complete "
                "safe Rust 2021 solution in a single ```rust block."
            )
            records.append(
                {
                    "task_id": task.task_id,
                    "kind": f"repair_{ver.failure_mode}",
                    "category": task.category,
                    "prompt": repair_prompt,
                    "response": ref_answer,
                }
            )
            stats["mined_repairs"] += 1
            print(
                f"  [{idx:02d}/{len(TRAIN_SYSTEMS_TASKS):02d}] {task.task_id:36s} | MINED {ver.failure_mode:20s} "
                f"codes={','.join(ver.error_codes)}",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[done] Wrote {len(records)} verified v2 SFT trajectories -> {out_path} | stats={stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
