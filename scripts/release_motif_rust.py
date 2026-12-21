#!/usr/bin/env python3
"""Stage C Release Pipeline for Cairn Motif-Rust-3B:

1. Full 156/156 Official `nuprl/MultiPL-E` (`humaneval-rs`) Head-to-Head Benchmark:
   - Base `Qwen/Qwen2.5-Coder-3B-Instruct`
   - `Motif-Rust-3B` Stage A SFT (100% blind on all 156/156 tasks!)
   - `Motif-Rust-3B` Stage B RLVR (explicitly split into 100% blind `[0..29]`, dev `[30..45]`, train `[46..155]`, and full `156/156`)
2. Merge Stage B RLVR LoRA into FP16 Hugging Face weights (`merge_and_unload()`).
3. Clone & build `llama-quantize` + `llama-tokenize` from `ggml-org/llama.cpp` (CPU-only, ~90s).
4. Export `motif-rust-3b-Q4_K_M.gguf` (~1.85 GB) & `motif-rust-3b-Q6_K.gguf` (~2.46 GB) + Ollama Modelfiles.
5. Run Mandatory `Tokenization Parity Test` (`HF apply_chat_template` Token IDs == `llama-tokenize --no-bos --ids`).
6. Clean temporary FP16 intermediates so `/kaggle/working/out` stays lean (~4.4 GB).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _find_kaggle_adapter(slug_hint: str) -> Path:
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.exists():
        raise FileNotFoundError(f"/kaggle/input not found while searching for {slug_hint}")
    # First search specifically matching slug_hint in path
    for cfg in sorted(kaggle_in.rglob("adapter_final/adapter_config.json")):
        if slug_hint in str(cfg).lower():
            return cfg.parent
    raise FileNotFoundError(f"Could not locate adapter_final for `{slug_hint}` under /kaggle/input")


def _summarize_splits(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    def _stats(sub: list[dict[str, Any]]) -> dict[str, float]:
        n = max(len(sub), 1)
        return {
            "n": len(sub),
            "compile_at_1_pct": round(100.0 * sum(bool(r["compiled"]) for r in sub) / n, 2),
            "pass_at_1_pct": round(100.0 * sum(bool(r["passed"]) for r in sub) / n, 2),
            "clippy_clean_pct": round(100.0 * sum(bool(r["clippy_clean"]) for r in sub) / n, 2),
            "borrow_checker_err_pct": round(100.0 * sum(bool(r["borrow_checker_error"]) for r in sub) / n, 2),
            "mean_tokens": round(sum(float(r["tokens"]) for r in sub) / n, 1),
            "mean_entropy": round(sum(float(r["mean_entropy"]) for r in sub) / n, 4),
        }

    return {
        "full_156": _stats(rows),
        "blind_0_29": _stats(rows[:30]),
        "dev_30_45": _stats(rows[30:46]),
        "rlvr_train_46_155": _stats(rows[46:]),
    }


def _run_eval_156(base_model: str, alias: str, adapter: Path | None, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "eval_rust.py"),
        "--models",
        base_model,
        "--model-alias",
        alias,
        "--suite",
        "multiple_e",
        "--max-new-tokens",
        "1024",
        "--repair-turns",
        "0",
        "--out-dir",
        str(out_dir),
    ]
    if adapter is not None:
        cmd.extend(["--adapter-path", str(adapter)])
    print(f"\n[release] Running Full 156/156 MultiPL-E eval for `{alias}` ...", flush=True)
    subprocess.run(cmd, check=True)
    rows = [json.loads(ln) for ln in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    splits = _summarize_splits(rows)
    return {"alias": alias, "adapter": str(adapter) if adapter else None, "splits": splits}


def _build_llama_cpp_tools(llama_dir: Path) -> tuple[Path, Path]:
    if not llama_dir.exists():
        print("[release] Cloning ggml-org/llama.cpp (shallow)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    # Install Python dependencies required by convert_hf_to_gguf.py
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"],
        check=True,
    )
    build_dir = llama_dir / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(llama_dir),
            "-B",
            str(build_dir),
            "-DGGML_CUDA=OFF",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "llama-quantize",
            "llama-tokenize",
            "-j",
            str(min(4, os.cpu_count() or 2)),
        ],
        check=True,
    )
    q_bin = build_dir / "bin" / "llama-quantize"
    t_bin = build_dir / "bin" / "llama-tokenize"
    if not q_bin.exists():
        # Some CMake generators put binaries directly under build_dir
        for cand in build_dir.rglob("llama-quantize"):
            if cand.is_file() and os.access(cand, os.X_OK):
                q_bin = cand
                break
    if not t_bin.exists():
        for cand in build_dir.rglob("llama-tokenize"):
            if cand.is_file() and os.access(cand, os.X_OK):
                t_bin = cand
                break
    return q_bin, t_bin


def main() -> int:
    p = argparse.ArgumentParser(description="Cairn Motif-Rust-3B Full 156 MultiPL-E + GGUF Q4_K_M/Q6_K Release")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p.add_argument("--sft-adapter", default="auto_sft")
    p.add_argument("--rlvr-adapter", default="auto_rlvr")
    p.add_argument("--release-variant", choices=["sft", "rlvr"], default="rlvr")
    p.add_argument("--model-name", default="motif-rust-3b")
    p.add_argument("--out-dir", default="/kaggle/working/out")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_dir = _find_kaggle_adapter("3b-sft") if args.sft_adapter == "auto_sft" else Path(args.sft_adapter)
    rlvr_dir = _find_kaggle_adapter("3b-rlvr") if args.rlvr_adapter == "auto_rlvr" else Path(args.rlvr_adapter)
    print(f"[release] SFT adapter : {sft_dir}", flush=True)
    print(f"[release] RLVR adapter: {rlvr_dir}", flush=True)

    full_report: dict[str, Any] = {"base_model": args.base_model, "models": []}
    if not args.skip_eval:
        eval_root = out_dir / "full156_eval"
        for alias, adp in [
            ("Qwen2.5-Coder-3B-Instruct (Base)", None),
            ("Motif-Rust-3B (Stage A SFT)", sft_dir),
            ("Motif-Rust-3B (Stage B RLVR)", rlvr_dir),
        ]:
            slug = alias.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            res = _run_eval_156(args.base_model, alias, adp, eval_root / slug)
            full_report["models"].append(res)
            (out_dir / "full156_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

        md_lines = [
            "### Full Official `nuprl/MultiPL-E` (`humaneval-rs`, `N = 156`) Comparison",
            "",
            "| Model | Full 156 Pass@1 | Full 156 Compile@1 | Blind `[0..29]` Pass@1 | Blind `[0..29]` Comp | Dev `[30..45]` Pass@1 | `[46..155]` Pass@1 | Avg Toks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in full_report["models"]:
            sp = m["splits"]
            md_lines.append(
                f"| `{m['alias']}` | **{sp['full_156']['pass_at_1_pct']:.1f}%** "
                f"| {sp['full_156']['compile_at_1_pct']:.1f}% "
                f"| **{sp['blind_0_29']['pass_at_1_pct']:.1f}%** "
                f"| {sp['blind_0_29']['compile_at_1_pct']:.1f}% "
                f"| {sp['dev_30_45']['pass_at_1_pct']:.1f}% "
                f"| {sp['rlvr_train_46_155']['pass_at_1_pct']:.1f}% "
                f"| {sp['full_156']['mean_tokens']:.1f} |"
            )
        md = "\n".join(md_lines) + "\n"
        (out_dir / "full156_table.md").write_text(md, encoding="utf-8")
        print("\n" + md, flush=True)

    # Export GGUF Q4_K_M & Q6_K from the winning release adapter (default Stage B RLVR, or Stage A SFT)
    chosen_adapter = rlvr_dir if args.release_variant == "rlvr" else sft_dir
    tmp_merge = Path("/tmp/cairn_release_tmp")
    if tmp_merge.exists():
        shutil.rmtree(tmp_merge)
    tmp_merge.mkdir(parents=True, exist_ok=True)

    llama_dir = Path("/tmp/llama.cpp")
    q_bin, t_bin = _build_llama_cpp_tools(llama_dir)
    print(f"[release] Built llama.cpp tools: quantize={q_bin}, tokenize={t_bin}", flush=True)

    # Import helpers from merge_and_export_gguf.py
    sys.path.insert(0, str(SCRIPT_DIR))
    import merge_and_export_gguf as exporter  # noqa: E402

    merged_hf = tmp_merge / "merged_hf"
    exporter.merge_lora_to_hf(args.base_model, str(chosen_adapter), merged_hf)

    f16_gguf = tmp_merge / f"{args.model_name}-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_hf),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    exported_files: dict[str, int] = {}
    for q in ("Q4_K_M", "Q6_K"):
        q_path = gguf_dir / f"{args.model_name}-{q}.gguf"
        subprocess.run([str(q_bin), str(f16_gguf), str(q_path), q], check=True)
        exported_files[q_path.name] = q_path.stat().st_size
        exporter.write_ollama_modelfile(gguf_dir / f"Modelfile.{q}", q_path.name, f"{args.model_name} ({q})")

    # Mandatory Tokenization Parity Test (HF apply_chat_template vs llama-tokenize --no-bos --ids)
    parity = exporter.run_tokenization_parity_test(merged_hf, gguf_dir / f"{args.model_name}-Q4_K_M.gguf", t_bin)
    (out_dir / "tokenization_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"[release] Tokenization Parity: {parity['passed']}/{parity['total']} (all_passed={parity['all_passed']})", flush=True)

    # Clean up large temporary FP16 files so only lean Q4_K_M + Q6_K GGUFs remain
    shutil.rmtree(tmp_merge, ignore_errors=True)
    release_summary = {
        "model_name": args.model_name,
        "release_variant": args.release_variant,
        "adapter_used": str(chosen_adapter),
        "exported_gguf_bytes": exported_files,
        "tokenization_parity_all_passed": parity["all_passed"],
    }
    (out_dir / "release_summary.json").write_text(json.dumps(release_summary, indent=2), encoding="utf-8")
    print("[release] DONE:", json.dumps(release_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
