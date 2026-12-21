#!/usr/bin/env python3
"""End-to-End Motif-Rust-3B v2 Training & Verification Pipeline (Google Colab T4 / Kaggle).

Addresses the exact diagnosed v1 gap (10/21 cleanly-compiling blind Cairn Systems `test_fail`):
1. Stage A-v2 (Systems-Repair SFT, warm-started from v1 Stage B RLVR LoRA):
   - Interleaves 50% Strandset-Rust-v1 replay + 50% verified `data/v2_systems_repair.jsonl`
     (excluding the 8 zero-leakage Systems dev tasks!).
   - Low LR (`5e-5`), `100` optimizer steps (`800` samples), dev selection on BOTH
     `MultiPL-E [30..45]` (`16`) AND `Systems Dev` (`8`).
2. Stage B-v2 (Systems-Focused Pass@1 RLVR):
   - Starts from winning Stage A-v2 adapter.
   - `dapo_drgrpo + MGPO + 80/20 + v2_pass_focus` (`0.15` compile / `+0.75` pass tests),
     `45` steps x `G=6` (`270` rollouts), `systems_ratio=0.75`, `temperature=0.85`, `max_new_tokens=640`,
     dev selection on BOTH `MultiPL-E [30..45]` + `Systems Dev` (`8`).
3. Stage C-v2 (Safe Tarball Packaging + 100% Blind Final Eval):
   - Immediately packs `adapter_v2_final.tar.gz` before evaluation/export.
   - Runs 100% blind held-out evaluation on `MultiPL-E [0..29]` (`30`) + `Cairn Rust Systems` (`21`)
     with `repair_turns=1` (merged FP16 speed!).
   - Optionally builds `llama.cpp` and exports `motif-rust-3b-v2-{Q6_K,Q4_K_M}.gguf` + Tokenization Parity Test.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def _run(cmd: list[str]) -> None:
    print(f"\n[v2] >>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _tar_adapter(adapter_dir: Path, out_tgz: Path) -> None:
    if out_tgz.exists():
        out_tgz.unlink()
    with tarfile.open(out_tgz, "w:gz") as tf:
        tf.add(adapter_dir, arcname="adapter_final")
    print(f"[v2] Packed {out_tgz.name} ({out_tgz.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Motif-Rust-3B v2 End-to-End Pipeline")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p.add_argument("--v1-adapter", required=True, help="Path to v1 Stage B RLVR adapter dir or .tar.gz")
    p.add_argument(
        "--skip-sft-adapter",
        default="",
        help="Optional existing Stage A-v2 adapter dir to skip Stage A-v2 and start directly at Stage B-v2 RLVR",
    )
    p.add_argument("--repair-jsonl", default="data/v2_systems_repair.jsonl")
    p.add_argument("--out-dir", default="/content/cairn_out_v2")
    p.add_argument("--sft-steps", type=int, default=100)
    p.add_argument("--rlvr-steps", type=int, default=45)
    p.add_argument("--rlvr-group-size", type=int, default=6)
    p.add_argument("--systems-dev-count", type=int, default=8)
    p.add_argument("--export-gguf", action="store_true", help="Also build llama.cpp and export Q6_K/Q4_K_M GGUFs")
    args = p.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = out_dir / "stage_a_v2_sft"
    rlvr_dir = out_dir / "stage_b_v2_rlvr"
    eval_dir = out_dir / "blind_eval_v2"
    repair_path = Path(args.repair_jsonl)
    if not repair_path.is_absolute():
        repair_path = REPO_ROOT / repair_path

    # 1. Stage A-v2: Systems-Repair SFT (warm-started from v1 RLVR adapter)
    if args.skip_sft_adapter:
        sft_adapter = Path(args.skip_sft_adapter)
        assert sft_adapter.exists(), f"--skip-sft-adapter does not exist: {sft_adapter}"
        print(f"[v2] Reusing completed Stage A-v2 adapter: {sft_adapter}", flush=True)
    else:
        _run(
            [
                sys.executable,
                str(SCRIPT_DIR / "train_sft_strandset.py"),
                "--model",
                args.base_model,
                "--init-adapter",
                str(args.v1_adapter),
                "--repair-jsonl",
                str(repair_path),
                "--repair-every",
                "2",
                "--systems-dev-count",
                str(args.systems_dev_count),
                "--out-dir",
                str(sft_dir),
                "--max-steps",
                str(args.sft_steps),
                "--max-samples",
                "1600",
                "--max-seq-len",
                "1536",
                "--grad-accum",
                "8",
                "--lr",
                "5e-5",
                "--eval-every-steps",
                "50",
                "--merge-top-k",
                "2",
            ]
        )
        sft_adapter = sft_dir / "adapter_final"
        _tar_adapter(sft_adapter, out_dir / "adapter_stage_a_v2.tar.gz")

    # 2. Stage B-v2: Systems-Focused Pass@1 RLVR
    _run(
        [
            sys.executable,
            str(SCRIPT_DIR / "train_rlvr_rust.py"),
            "--model",
            args.base_model,
            "--init-adapter",
            str(sft_adapter),
            "--out-dir",
            str(rlvr_dir),
            "--algo",
            "dapo_drgrpo",
            "--reward-phase",
            "v2_pass_focus",
            "--systems-dev-count",
            str(args.systems_dev_count),
            "--systems-ratio",
            "0.75",
            "--steps",
            str(args.rlvr_steps),
            "--prompts-per-step",
            "2",
            "--group-size",
            str(args.rlvr_group_size),
            "--max-new-tokens",
            "640",
            "--temperature",
            "0.85",
            "--lr",
            "8e-6",
            "--eval-every-steps",
            "15",
        ]
    )
    v2_adapter = rlvr_dir / "adapter_final"
    _tar_adapter(v2_adapter, out_dir / "adapter_v2_final.tar.gz")

    # 3. 100% Blind Held-Out Evaluation (MultiPL-E [0..29] + 21 Cairn Systems, repair_turns=1)
    _run(
        [
            sys.executable,
            str(SCRIPT_DIR / "eval_rust.py"),
            "--models",
            args.base_model,
            "--model-alias",
            "Motif-Rust-3B-v2",
            "--adapter-path",
            str(v2_adapter),
            "--suite",
            "both",
            "--limit",
            "30",
            "--max-new-tokens",
            "1024",
            "--repair-turns",
            "1",
            "--out-dir",
            str(eval_dir),
        ]
    )

    if args.export_gguf:
        sys.path.insert(0, str(SCRIPT_DIR))
        import release_motif_rust as rel  # noqa: E402
        import merge_and_export_gguf as exp  # noqa: E402

        llama_dir = Path("/tmp/llama.cpp")
        q_bin, t_bin = rel._build_llama_cpp_tools(llama_dir)
        tmp_merge = Path("/tmp/cairn_v2_merge")
        if tmp_merge.exists():
            shutil.rmtree(tmp_merge)
        tmp_merge.mkdir(parents=True, exist_ok=True)
        merged_hf = tmp_merge / "merged_hf"
        exp.merge_lora_to_hf(args.base_model, str(v2_adapter), merged_hf)
        f16_gguf = tmp_merge / "motif-rust-3b-v2-f16.gguf"
        _run(
            [
                sys.executable,
                str(llama_dir / "convert_hf_to_gguf.py"),
                str(merged_hf),
                "--outfile",
                str(f16_gguf),
                "--outtype",
                "f16",
            ]
        )
        gguf_dir = out_dir / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        for q in ("Q6_K", "Q4_K_M"):
            qp = gguf_dir / f"motif-rust-3b-v2-{q}.gguf"
            _run([str(q_bin), str(f16_gguf), str(qp), q])
            exp.write_ollama_modelfile(gguf_dir / f"Modelfile.{q}", qp.name, f"motif-rust-3b-v2 ({q})")
        parity = exp.run_tokenization_parity_test(merged_hf, gguf_dir / "motif-rust-3b-v2-Q6_K.gguf", t_bin)
        (out_dir / "tokenization_parity_v2.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
        print(f"[v2] Tokenization Parity: {parity['passed']}/{parity['total']} (all_passed={parity['all_passed']})", flush=True)
        shutil.rmtree(tmp_merge, ignore_errors=True)

    summary = {
        "pipeline": "motif-rust-3b-v2",
        "elapsed_sec": round(time.time() - t0, 1),
        "sft_steps": args.sft_steps,
        "rlvr_steps": args.rlvr_steps,
        "rlvr_group_size": args.rlvr_group_size,
        "systems_dev_count": args.systems_dev_count,
        "adapter_tgz": str(out_dir / "adapter_v2_final.tar.gz"),
    }
    (out_dir / "v2_pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[v2] ALL DONE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
