#!/usr/bin/env python3
"""Headless Local Consumer GPU Benchmark for Cairn Motif-Rust (RTX 3050m 4 GB Reference).

Measures real local GGUF usability WITHOUT any GUI VRAM tax:
- Dedicated VRAM (nvidia-smi + Windows GPU Adapter Memory counter)
- Windows Shared GPU Memory spillover detection (rejects silent WDDM sysmem fallback!)
- Decode tok/s, prompt processing tok/s, TTFT
- Quantization Retention (`QR_q = Pass@1_q / Pass@1_FP16`, `delta_q_pp`)
- Unified `cairn.trace.v1` JSONL trace export compatible with DuckDB & Hugging Face CairnLab
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def compute_quantization_retention(pass_q_pct: float, pass_fp16_pct: float) -> dict[str, float]:
    """Compute Quantization Retention ratio QR_q and absolute percentage-point delta."""
    qr = (pass_q_pct / pass_fp16_pct) if pass_fp16_pct > 0.0 else 0.0
    return {
        "pass_fp16_pct": round(pass_fp16_pct, 2),
        "pass_quant_pct": round(pass_q_pct, 2),
        "qr_ratio": round(qr, 4),
        "qr_pct": round(qr * 100.0, 2),
        "delta_pp": round(pass_q_pct - pass_fp16_pct, 2),
    }


def build_cairn_trace_record(
    *,
    experiment_id: str,
    model: str,
    quantization: str,
    device: str,
    task_id: str,
    compiled: bool,
    passed: bool,
    generated_tokens: int,
    decode_tps: float,
    dedicated_vram_mib: float,
    shared_gpu_mib: float,
    mean_entropy: float | None = None,
    seed: int = 2027,
) -> dict[str, Any]:
    """Construct a schema-compliant `cairn.trace.v1` JSONL record."""
    return {
        "schema": "cairn.trace.v1",
        "experiment_id": experiment_id,
        "model": model,
        "quantization": quantization,
        "backend": "llama.cpp-cli",
        "device": device,
        "seed": seed,
        "task_id": task_id,
        "metrics": {
            "compiled": compiled,
            "passed": passed,
            "generated_tokens": generated_tokens,
            "decode_tps": round(decode_tps, 2),
            "mean_entropy": round(mean_entropy, 4) if mean_entropy is not None else None,
            "dedicated_vram_mib": round(dedicated_vram_mib, 1),
            "shared_gpu_mib": round(shared_gpu_mib, 1),
            "true_full_gpu": shared_gpu_mib < 256.0,
        },
    }


def query_gpu_memory_mib() -> dict[str, float]:
    """Query both Dedicated VRAM (nvidia-smi) and Windows Shared GPU Memory (WDDM counter)."""
    dedicated = 0.0
    shared = 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            dedicated = float(parts[0])
    except Exception:
        pass

    if os.name == "nt":
        try:
            ps_cmd = (
                "Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue | "
                "ForEach-Object { $_.CounterSamples | Measure-Object -Property CookedValue -Maximum | "
                "Select-Object -ExpandProperty Maximum }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip().replace(",", "."))
                shared = val / (1024.0 * 1024.0)
        except Exception:
            pass
    return {"dedicated_mib": round(dedicated, 1), "shared_mib": round(shared, 1)}


def run_llama_speed_probe(
    llama_cli: Path,
    gguf_path: Path,
    *,
    context: int,
    kv_type: str,
    flash_attn: bool,
    ngl: int,
    n_predict: int,
    prompt: str,
    lookup_ngram: bool = False,
) -> dict[str, Any]:
    mem_before = query_gpu_memory_mib()
    cmd = [
        str(llama_cli),
        "-m",
        str(gguf_path),
        "-ngl",
        str(ngl),
        "-c",
        str(context),
        "-b",
        "128",
        "-ub",
        "64",
        "-n",
        str(n_predict),
        "--temp",
        "0",
        "--seed",
        "2027",
        "-no-cnv",
        "-p",
        prompt,
    ]
    if flash_attn:
        cmd.extend(["-fa", "on"])
    if kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    if lookup_ngram:
        cmd.extend(["--lookup-ngram-min", "3"])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    elapsed = time.perf_counter() - t0
    mem_after = query_gpu_memory_mib()
    combined = f"{proc.stdout}\n{proc.stderr}"

    # Parse llama.cpp eval / prompt eval speeds if present
    pp_match = re.search(r"prompt eval time\s*=.*?([\d.]+)\s+tokens per second", combined)
    tg_match = re.search(r"eval time\s*=.*?([\d.]+)\s+tokens per second", combined)
    return {
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "context": context,
        "kv_type": kv_type,
        "flash_attn": flash_attn,
        "ngl": ngl,
        "lookup_ngram": lookup_ngram,
        "prompt_tps": float(pp_match.group(1)) if pp_match else None,
        "decode_tps": float(tg_match.group(1)) if tg_match else None,
        "dedicated_vram_before_mib": mem_before["dedicated_mib"],
        "dedicated_vram_after_mib": mem_after["dedicated_mib"],
        "shared_gpu_before_mib": mem_before["shared_mib"],
        "shared_gpu_after_mib": mem_after["shared_mib"],
        "shared_gpu_delta_mib": round(mem_after["shared_mib"] - mem_before["shared_mib"], 1),
        "true_full_gpu": (mem_after["shared_mib"] - mem_before["shared_mib"]) < 128.0 and proc.returncode == 0,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Headless RTX 3050m 4 GB Local GGUF Benchmark Matrix")
    p.add_argument("--llama-cli", required=True, help="Path to llama-cli / llama-cli.exe")
    p.add_argument("--gguf", required=True, help="Path to quantized GGUF model (Q4_K_M or Q6_K)")
    p.add_argument("--out-json", default="runs/local_rtx3050m_matrix.json")
    p.add_argument("--n-predict", type=int, default=256)
    args = p.parse_args()

    llama_cli = Path(args.llama_cli)
    gguf_path = Path(args.gguf)
    if not llama_cli.exists():
        raise FileNotFoundError(f"llama-cli not found: {llama_cli}")
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    prompt = (
        "<|im_start|>system\nYou are Motif-Rust, an expert Rust systems programmer.<|im_end|>\n"
        "<|im_start|>user\nImplement a safe generic RingBuffer<T> in Rust with push, pop, len, and is_empty.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    matrix = [
        {"id": "A_f16kv_4k", "context": 4096, "kv_type": "f16", "flash_attn": True, "ngl": 99, "lookup_ngram": False},
        {"id": "B_q8kv_4k", "context": 4096, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "lookup_ngram": False},
        {"id": "C_q8kv_8k", "context": 8192, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "lookup_ngram": False},
        {"id": "D_q8kv_8k_ngram", "context": 8192, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "lookup_ngram": True},
    ]

    results = []
    for cfg in matrix:
        print(f"[bench] Running {cfg['id']} ...", flush=True)
        res = run_llama_speed_probe(
            llama_cli,
            gguf_path,
            context=cfg["context"],
            kv_type=cfg["kv_type"],
            flash_attn=cfg["flash_attn"],
            ngl=cfg["ngl"],
            n_predict=args.n_predict,
            prompt=prompt,
            lookup_ngram=cfg["lookup_ngram"],
        )
        res["id"] = cfg["id"]
        results.append(res)
        print(
            f"  -> rc={res['returncode']} decode={res['decode_tps']} tok/s "
            f"shared_delta={res['shared_gpu_delta_mib']} MiB full_gpu={res['true_full_gpu']}",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] Saved local benchmark matrix -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
