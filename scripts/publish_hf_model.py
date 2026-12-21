#!/usr/bin/env python3
"""Build publication-grade HF Model Card and publish `CairnLab/motif-rust-3b` to Hugging Face.

Uploads:
- `README.md` (with verified YAML metadata, `qwen-research` license, 156/156 + Systems + RTX 3050m QR_q tables)
- `motif-rust-3b-Q4_K_M.gguf` (1.80 GiB) + `Modelfile.Q4_K_M`
- `motif-rust-3b-Q6_K.gguf` (2.36 GiB) + `Modelfile.Q6_K`
- `adapter_rlvr/` (LoRA Stage B RLVR adapter weights & config)
- `tokenization_parity.json`, `full156_report.json`, `local_rtx3050m/` bench summaries & `assets/motif_rust_3b_results.png`

Requires `HF_TOKEN` env var with Write permission to `CairnLab`. Never hardcodes tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def _retry(label: str, fn: Callable[[], T], attempts: int = 8, base_delay: float = 2.0) -> T:
    last_exc: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}".lower()
            transient = any(
                k in msg
                for k in ("eof", "ssl", "connect", "timeout", "remoteprotocol", "reset", "broken pipe", "502", "503", "504")
            )
            if not transient or i == attempts:
                raise
            last_exc = exc
            wait = min(base_delay * i, 12.0)
            print(f"  [retry {i}/{attempts}] {label} -> {type(exc).__name__}; waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def render_model_card(
    report: dict[str, Any],
    *,
    matrix_q4: list[dict[str, Any]] | None = None,
    matrix_q6: list[dict[str, Any]] | None = None,
    qr_q4: dict[str, Any] | None = None,
    qr_q6: dict[str, Any] | None = None,
) -> str:
    local_hw_section = ""
    if matrix_q4 or matrix_q6 or qr_q4 or qr_q6:
        lines = [
            "## Local Consumer Hardware Verification (`NVIDIA RTX 3050 Laptop GPU 4 GB`, Windows 10, `llama.cpp b13559 CUDA 13.5`)",
            "",
            "All local measurements are collected **headless** via `llama-server.exe -np 1 -fa on` while continuously polling **both** `nvidia-smi` Dedicated VRAM and Windows WDDM `\\GPU Adapter Memory(*)\\Shared Usage` to verify **true full-GPU execution** (zero silent system-RAM spillover).",
            "",
        ]
        for label, mat in (
            ("`motif-rust-3b-Q6_K.gguf` (`2.36 GiB` — Recommended Quality Default)", matrix_q6),
            ("`motif-rust-3b-Q4_K_M.gguf` (`1.80 GiB` — Ultra-Light / Multitasking)", matrix_q4),
        ):
            if not mat:
                continue
            lines.extend(
                [
                    f"### Hardware Matrix — {label}",
                    "",
                    "| Profile | Context | KV Cache | Speculation | Prompt tok/s | Decode tok/s | Peak Dedicated VRAM | Windows Shared Δ | True Full-GPU |",
                    "|---|---:|---|---|---:|---:|---:|---:|---|",
                ]
            )
            for row in mat:
                spec_lbl = "ngram-simple (4/16)" if row.get("ngram_spec") else "none"
                if row.get("ngram_accept_rate_pct") is not None:
                    spec_lbl += f" ({row['ngram_accept_rate_pct']}% acc)"
                lines.append(
                    f"| `{row['id']}` | `{row['context']}` | `{row['kv_type']}` | {spec_lbl} "
                    f"| {row.get('prompt_tps') or '—'} | **{row.get('decode_tps') or '—'}** "
                    f"| {row.get('peak_dedicated_mib')} MiB | {row.get('shared_delta_mib')} MiB "
                    f"| {'✅' if row.get('true_full_gpu') else '❌'} |"
                )
            lines.append("")

        if qr_q4 or qr_q6:
            lines.extend(
                [
                    "### Local Quantization Retention (`QR_q = Pass@1_q / Pass@1_FP16`, Real Local `rustc 1.98 + clippy`)",
                    "",
                    "| Precision | Size | Blind `MultiPL-E [0..29]` Comp | Blind `MultiPL-E [0..29]` Pass@1 | `QR_q` (`Δ_q`) | Blind `Systems (21)` Comp | Blind `Systems (21)` Pass@1 | Local Decode | Peak VRAM | Shared Δ |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    "| FP16 Reference (Kaggle T4) | 5.75 GiB | 100.0% | 86.7% | 100.0% (`0.0 pp`) | 57.1% | 9.5% | 13.5 tok/s | — | — |",
                ]
            )
            for qobj in (qr_q4, qr_q6):
                if not qobj:
                    continue
                ms = (qobj.get("suites") or {}).get("multiple_e_humaneval_rs") or {}
                sy = (qobj.get("suites") or {}).get("cairn_systems") or {}
                qr = ms.get("quantization_retention") or {}
                mem = qobj.get("memory") or {}
                lines.append(
                    f"| **`{qobj['quantization']}`** | {qobj['gguf_size_mib'] / 1024:.2f} GiB "
                    f"| {ms.get('compile_at_1_pct', 0):.1f}% | **{ms.get('pass_at_1_pct', 0):.1f}%** "
                    f"| **{qr.get('qr_pct', 0):.1f}%** (`{qr.get('delta_pp', 0):+.1f} pp`) "
                    f"| **{sy.get('compile_at_1_pct', 0):.1f}%** | **{sy.get('pass_at_1_pct', 0):.1f}%** "
                    f"| **{ms.get('mean_decode_tps', 0):.1f} tok/s** "
                    f"| {mem.get('peak_dedicated_mib', 0):.0f} MiB | {mem.get('shared_delta_mib', 0):.1f} MiB |"
                )
            lines.append("")
            lines.append(
                "*(Note: on `N = 30`, the `+3.3 pp` [`+1` task] difference between local `Q6_K` and cloud `FP16` reflects minor greedy tie-breaking differences between `llama.cpp CUDA sm_86` and `PyTorch Turing FP16` kernels. Crucially, `Q6_K` fits 100% inside `4 GB VRAM` with `0.0 MiB` Windows Shared spillover and avoids the `-14.2 pp` Systems Rust compilation dip seen in `Q4_K_M`.)*"
            )
            lines.append("")
        local_hw_section = "\n".join(lines) + "\n"

    return f"""---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE
language:
  - en
pipeline_tag: text-generation
library_name: transformers
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
datasets:
  - Fortytwo-Network/Strandset-Rust-v1
  - nuprl/MultiPL-E
  - CairnLab/cairn-verifiable-eval-traces
tags:
  - cairn
  - motif
  - rust
  - code
  - rlvr
  - gguf
  - local-ai
  - compiler-verified
model-index:
  - name: motif-rust-3b
    results:
      - task:
          type: text-generation
          name: Rust Code Generation (MultiPL-E humaneval-rs, Blind [0..29])
        dataset:
          type: nuprl/MultiPL-E
          name: humaneval-rs (Blind Held-Out [0..29], N=30)
        metrics:
          - name: Pass@1
            type: accuracy
            value: 86.7
          - name: Compile@1
            type: accuracy
            value: 100.0
          - name: ClippyClean@1
            type: accuracy
            value: 100.0
      - task:
          type: text-generation
          name: Rust Code Generation (MultiPL-E humaneval-rs, Full N=156)
        dataset:
          type: nuprl/MultiPL-E
          name: humaneval-rs (Full N=156)
        metrics:
          - name: Pass@1
            type: accuracy
            value: 68.6
          - name: Compile@1
            type: accuracy
            value: 88.5
          - name: ClippyClean@1
            type: accuracy
            value: 81.4
---

<p align="center">
  <img src="https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/motif.jpg" alt="Motif" width="140" style="border-radius: 10px;" />
</p>

# Cairn `Motif-Rust-3B` (`CAIRN-TR-2026-03`)

**`Motif-Rust-3B`** is a compact `3B` local Rust specialist from **[Cairn Artificial Intelligence](https://cairnlab.cv)**, post-trained with **curated safe-Rust SFT (`Strandset-Rust-v1`)** followed by **Compiler-in-the-Loop RLVR (`Dr.GRPO + DAPO + MGPO + 80/20 High-Entropy Fork Mask`)** verified against real `rustc` and `clippy-driver` (`0` warnings, `0` `unsafe`).

Engineered specifically to run **100% on-GPU inside consumer `4 GB VRAM` laptops** (`Q4_K_M` = **`1.80 GiB`** + `Q8_0` KV @ `8K` = `153 MiB`) with verified **3/3 byte-for-byte Tokenization Parity** between Hugging Face and `llama.cpp`.

<p align="center">
  <img src="assets/motif_rust_3b_results.png" alt="Motif-Rust-3B Evaluation Results" width="96%" />
</p>

- **Base Model:** [`Qwen/Qwen2.5-Coder-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
- **Technical Report:** [`CAIRN-TR-2026-03`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/REPORT.md)
- **Honest Post-Mortem Research Paper (`CAIRN-TR-2026-03B`):** [`POSTMORTEM_PAPER.md`](POSTMORTEM_PAPER.md) — *When Domain Compression Breaks General Reasoning: 5 Mistakes Made, `v2` Negative Ablation, and Exact Narrow Capability Envelope*
- **Full Reproducible Code & Verifier (Apache-2.0):** [`Cairn-Artificial-intelligence/cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust)
- **Weights License:** Inherits `qwen-research` from `Qwen/Qwen2.5-Coder-3B-Instruct` (non-commercial research).

---

## Verified Benchmark Results (`rustc 1.100.1 + clippy 0.1.100`, `temp=0.0`, `repair=0`)

### 1. Official `nuprl/MultiPL-E` (`humaneval-rs`, `N = 156`, Zero-Leakage Split Disclosure)

To maintain strict scientific transparency, we separate the **100% blind held-out split (`[0..29]`)**, **dev selection split (`[30..45]`)**, and **Stage B RLVR prompt split (`[46..155]`)**. Note that **Stage A SFT is 100% blind on all 156/156 tasks**.

| Model | Full `156` Pass@1 | Full `156` Compile@1 | Full `156` ClippyClean | Blind `[0..29]` Pass@1 | Blind `[0..29]` Compile@1 | Dev `[30..45]` Pass@1 | `[46..155]` Pass@1 | Avg Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-3B-Instruct` (Base) | 61.5% (`96/156`) | 85.9% | 71.8% | 76.7% (`23/30`) | 86.7% | 68.8% | 56.4% | 109.2 |
| `Motif-Rust-3B` (Stage A SFT — *100% blind*) | 63.5% (`99/156`) | 82.0% | 77.6% | **86.7%** (`+10.0`) | 96.7% | **81.2%** (`+12.4`) | 54.5% | **75.1** (`-31.2%`) |
| **`Motif-Rust-3B` (Stage B RLVR — Release)** | **68.6%** (`107/156`, **`+7.1`**) | **88.5%** (`+2.6`) | **81.4%** (`+9.6`) | **86.7%** (`+10.0`) | **100.0%** (`30/30`!) | **81.2%** (`+12.4`) | **61.8%** (`+5.4`) | 79.4 (`-27.3%`) |

*(Comparison on identical blind `MultiPL-E [0..29]`, FP16: `Qwen3.5-2B` = `46.7%`, `MiniCPM5-2B` = `63.3%`, `Qwen3.5-4B` = `63.3%`, Base `Qwen2.5-Coder-3B` = `76.7%`, **`Motif-Rust-3B` = `86.7%` Pass@1 & `100.0%` Compile@1 / ClippyClean**.)*

### 2. Blind `Cairn Rust Systems & Borrow-Checker Suite` (`N = 21`) & Honest `v2` Ablation

| Model (`FP16`, 100% Blind) | `MultiPL-E [0..29]` Pass@1 | `Systems` Compile@1 | `Systems` ClippyClean@1 | `Systems` BC Err% | `Systems` Pass@1 | `Systems` Pass@1+R1 | Avg Toks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-3B-Instruct` (Base) | 76.7% | 28.6% | 9.5% | 23.8% | **19.1%** | 23.8% | 283.3 |
| `Motif-Rust-3B` (Stage A SFT) | **86.7%** | 52.4% (`1.83×`) | 23.8% (`2.5×`) | **4.8%** (`5×↓`) | 9.5% | **23.8%** | 245.9 |
| **`Motif-Rust-3B v1` (Stage B RLVR — Official Release)** | **86.7%** (`100%` Comp) | **57.1%** (**`2.0×`**) | **38.1%** (**`4.0×`**) | **4.8%** (**`5×↓`**) | 9.5% | **23.8%** | **242.6** |
| `Motif-Rust-3B v2` *(Ablation — Not Promoted)* | 83.3% (`96.7%` Comp) | 47.6% | 23.8% | 14.3% | **14.3%** | 19.1% | 250.0 |

### 3. Second External Standard Benchmark: 100% Blind `SYSUSELab/RustEvo2` (`N = 50`, `RTX 3050m 4 GB`, `rustc 1.98`)

| Quantization | N | Compile@1 | Raw Pass@1 | Pass@1+R1 | BC Err% | Avg Toks | Decode (`RTX 3050m`) | Peak VRAM | Shared Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Motif-Rust-3B v1` (`Q6_K`, `2.36 GiB`)** | 50 | **74.0%** (`37/50`) | **66.0%** (`33/50`) | **74.0%** (`37/50`, `+8.0`) | **4.0%** | **46.4** | **61.2 tok/s** | `3467 MiB` | **0.0 MiB** ✅ |
| `Motif-Rust-3B v1` (`Q4_K_M`, `1.80 GiB`) | 50 | 70.0% (`35/50`) | 62.0% (`31/50`) | 72.0% (`36/50`, `+10.0`) | **4.0%** | 47.7 | **76.3 tok/s** | `2889 MiB` | **0.0 MiB** ✅ |

{local_hw_section}---

## Quickstart (Local Consumer GPU — `4 GB VRAM`)

### `llama.cpp` (`RTX 3050m 4 GB` Recommended Profiles)
```bash
# Recommended Quality Default: Q6_K (2.36 GiB, 61.4-76.4 tok/s, 3477 MiB Peak VRAM, 0.0 MiB Shared spillover)
llama-server -m motif-rust-3b-Q6_K.gguf -ngl 99 -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja --spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16

# Ultra-Light / Multitasking: Q4_K_M (1.80 GiB, 76.8-96.7 tok/s, 2897 MiB Peak VRAM, 0.0 MiB Shared spillover)
llama-server -m motif-rust-3b-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja --spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16
```

### Ollama
```bash
ollama create motif-rust-3b -f Modelfile.Q6_K
ollama run motif-rust-3b "Implement a safe generic RingBuffer<T> in Rust 2021 with zero unsafe."
```

### Files Included
- `motif-rust-3b-Q6_K.gguf` (`2.36 GiB`) — **recommended quality default** even on `4 GB VRAM` GPUs (zero Systems Rust quantization loss, `0.0 MiB` Shared spillover)
- `motif-rust-3b-Q4_K_M.gguf` (`1.80 GiB`) — ultra-fast / multitasking profile (`76.8–96.7 tok/s` on `RTX 3050m 4 GB`)
- `Modelfile.Q4_K_M`, `Modelfile.Q6_K` — ready-to-import Ollama configs
- `adapter_rlvr/` — original LoRA (`r=32, alpha=64`) Stage B RLVR weights on top of `Qwen/Qwen2.5-Coder-3B-Instruct`
- `tokenization_parity.json` — verified `3/3 PASS` Token ID parity proof (`HF` vs `llama-tokenize`)
- `full156_report.json` — exact machine-readable split breakdown

---

## Honest Capability Envelope, Limitations & Post-Mortem (`CAIRN-TR-2026-03B`)

> **Read the full forensic post-mortem paper:** [`POSTMORTEM_PAPER.md`](POSTMORTEM_PAPER.md)

### Where `Motif-Rust-3B v1` Actually Excels (Super-Narrow Regimes)
1. **Offline Single-Function Algorithmic Rust & IDE Completion (`4 GB VRAM`):** `100.0%` (`30/30`) Compile@1 and `90.0%` Pass@1 (`Q6_K`) on blind `MultiPL-E [0..29]` at `61–97 tok/s` with `0.0 MiB` RAM spillover.
2. **Compiler-in-the-Loop Automated Repair:** `66.0% → 74.0%` (`+8.0 pp`) on blind `SYSUSELab/RustEvo2` with 1-turn `rustc` feedback, and **`135.33 tok/s`** live `clippy-driver` Auto-Repair inside [`Cairn Slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate) using `ngram-simple` speculation.
3. **Borrow-Checker Hygiene & Safe Clippy Cleanup:** `5×` fewer borrow-checker errors (`23.8% → 4.8%`) and `4×` higher `0`-warning Clippy cleanliness (`9.5% → 38.1%`).

### Where `Motif-Rust-3B v1` Is Weak (Do NOT Use Here)
1. **No `<think>` Reasoning Mode:** Built on 2024 non-thinking `Qwen2.5-Coder-3B-Instruct`. On `250+`-token stateful Systems Rust (`Cairn Systems`), `10/21` cleanly compiling outputs still fail unit assertions (`9.5%–14.3%` raw Pass@1).
2. **Not a General / Multilingual / Web Chatbot:** Single-turn English-only Rust SFT compressed response length (`-31%`) without multi-turn or identity replay — in general chat / HTML game generation, it degrades into placeholder stubs (`// Add code here`) and retains upstream `Alibaba Cloud` identity.
3. **Why `v2` Was Not Promoted:** Our `v2` ablation (included transparently under `ablations/v2_systems_repair/`) repeated `62` self-mined repair trajectories at `50%` SFT replay, jumping `+12.5 pp` on Dev while regressing on `7/8` blind metrics — confirming the small-model `<1,000`-sample memorization hazard.
4. **Next Generation (`Motif-4B`):** Switching to Apache-2.0 **`Qwen/Qwen3.5-4B`** (native `<think>`, `32 KiB/tok` KV) with `10k–30k+` teacher `<think>` traces, `75/25` multi-turn RU/EN + Cairn identity replay, **On-Policy Self-Distillation (`OPSD`)**, and iterative-context RLVR.
5. **License Notice:** Derivative weights inherit `qwen-research` (non-commercial research) from `Qwen/Qwen2.5-Coder-3B-Instruct`. All Cairn code, harnesses, and papers are Apache-2.0.
"""


def main() -> int:
    p = argparse.ArgumentParser(description="Generate Model Card and publish CairnLab/motif-rust-3b to Hugging Face")
    p.add_argument("--org", default="CairnLab")
    p.add_argument("--repo-name", default="motif-rust-3b")
    p.add_argument("--release-out", default="artifacts/cairn-motif-rust-3b-release/out")
    p.add_argument("--rlvr-adapter", default="artifacts/cairn-motif-rust-3b-rlvr/out/adapter_final")
    p.add_argument("--local-bench-dir", default="runs/local_rtx3050m")
    p.add_argument("--dry-run-card-only", action="store_true", help="Only render README.md locally without uploading")
    p.add_argument("--disable-xet", action="store_true", default=True, help="Set HF_HUB_DISABLE_XET=1 for reliable LFS uploads")
    args = p.parse_args()

    if args.disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"

    repo_root = Path(__file__).resolve().parent.parent
    report = json.loads((repo_root / "report.json").read_text(encoding="utf-8"))
    bench_dir = repo_root / args.local_bench_dir
    matrix_q4 = json.loads((bench_dir / "matrix_q4_k_m.json").read_text(encoding="utf-8")) if (bench_dir / "matrix_q4_k_m.json").exists() else None
    matrix_q6 = json.loads((bench_dir / "matrix_q6_k.json").read_text(encoding="utf-8")) if (bench_dir / "matrix_q6_k.json").exists() else None
    qr_q4 = json.loads((bench_dir / "qr_eval_q4_k_m.json").read_text(encoding="utf-8")) if (bench_dir / "qr_eval_q4_k_m.json").exists() else None
    qr_q6 = json.loads((bench_dir / "qr_eval_q6_k.json").read_text(encoding="utf-8")) if (bench_dir / "qr_eval_q6_k.json").exists() else None

    card = render_model_card(report, matrix_q4=matrix_q4, matrix_q6=matrix_q6, qr_q4=qr_q4, qr_q6=qr_q6)
    stage_dir = repo_root / "runs" / "hf_release_card"
    stage_dir.mkdir(parents=True, exist_ok=True)
    card_path = stage_dir / "README.md"
    card_path.write_text(card, encoding="utf-8")
    print(f"[card] Rendered Model Card -> {card_path} ({len(card)} chars)", flush=True)
    if args.dry_run_card_only:
        return 0

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var not set! Export a Write token for CairnLab before uploading.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo_id = f"{args.org}/{args.repo_name}"
    info = _retry("whoami", lambda: api.whoami())
    print(f"[auth] Logged in as `{info.get('name')}` -> target `{repo_id}`", flush=True)

    _retry("create_repo", lambda: api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True))

    release_out = repo_root / args.release_out
    gguf_dir = release_out / "gguf"
    rlvr_adapter = repo_root / args.rlvr_adapter

    uploads: list[tuple[Path, str]] = [
        (card_path, "README.md"),
        (repo_root / "PAPER_POSTMORTEM.md", "POSTMORTEM_PAPER.md"),
        (repo_root / "REPORT.md", "REPORT.md"),
        (repo_root / "assets" / "motif_rust_3b_results.png", "assets/motif_rust_3b_results.png"),
        (release_out / "full156_report.json", "full156_report.json"),
        (release_out / "tokenization_parity.json", "tokenization_parity.json"),
        (gguf_dir / "Modelfile.Q4_K_M", "Modelfile.Q4_K_M"),
        (gguf_dir / "Modelfile.Q6_K", "Modelfile.Q6_K"),
    ]
    for name in ("matrix_q4_k_m.json", "matrix_q6_k.json", "qr_eval_q4_k_m.json", "qr_eval_q6_k.json", "cairn_trace_q4_k_m.jsonl", "cairn_trace_q6_k.jsonl"):
        fp = bench_dir / name
        if fp.exists():
            uploads.append((fp, f"local_rtx3050m/{name}"))
    rustevo_dir = repo_root / "runs" / "rustevo2_rtx3050m"
    for name in ("rustevo2_q6_k_summary.json", "rustevo2_q4_k_m_summary.json", "cairn_trace_rustevo2_q6_k.jsonl", "cairn_trace_rustevo2_q4_k_m.jsonl"):
        fp = rustevo_dir / name
        if fp.exists():
            uploads.append((fp, f"rustevo2_rtx3050m/{name}"))
    v2_out = repo_root / "artifacts" / "cairn-motif-rust-3b-v2" / "out"
    for local_p, remote_p in (
        (v2_out / "blind_eval_v2" / "summary.json", "ablations/v2_systems_repair/blind_eval_v2_summary.json"),
        (v2_out / "blind_eval_v2" / "summary.md", "ablations/v2_systems_repair/blind_eval_v2_summary.md"),
        (v2_out / "stage_a_v2_sft" / "selected_checkpoint.json", "ablations/v2_systems_repair/sft_selected_checkpoint.json"),
        (v2_out / "stage_b_v2_rlvr" / "rlvr_dev_history.json", "ablations/v2_systems_repair/rlvr_dev_history.json"),
        (v2_out / "stage_b_v2_rlvr" / "rlvr_metrics.jsonl", "ablations/v2_systems_repair/rlvr_metrics.jsonl"),
        (v2_out / "adapter_v2_final.tar.gz", "ablations/v2_systems_repair/adapter_v2_final.tar.gz"),
    ):
        if local_p.exists():
            uploads.append((local_p, remote_p))

    for local_p, remote_p in uploads:
        if not local_p.exists():
            print(f"[skip] Missing optional file: {local_p}", flush=True)
            continue
        print(f"[upload] {remote_p} ({local_p.stat().st_size / 1e6:.2f} MB)...", flush=True)
        _retry(
            f"upload_file({remote_p})",
            lambda lp=local_p, rp=remote_p: api.upload_file(
                path_or_fileobj=str(lp),
                path_in_repo=rp,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {rp} for Cairn Motif-Rust-3B",
            ),
        )

    if rlvr_adapter.exists():
        print(f"[upload] adapter_rlvr/ from {rlvr_adapter}...", flush=True)
        _retry(
            "upload_folder(adapter_rlvr)",
            lambda: api.upload_folder(
                folder_path=str(rlvr_adapter),
                path_in_repo="adapter_rlvr",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Upload Stage B RLVR LoRA adapter for Motif-Rust-3B",
            ),
        )

    for gguf_name in ("motif-rust-3b-Q4_K_M.gguf", "motif-rust-3b-Q6_K.gguf"):
        gp = gguf_dir / gguf_name
        if not gp.exists():
            raise FileNotFoundError(f"Expected GGUF missing: {gp}")
        print(f"[upload] {gguf_name} ({gp.stat().st_size / 1e9:.2f} GB)...", flush=True)
        _retry(
            f"upload_file({gguf_name})",
            lambda lp=gp, rp=gguf_name: api.upload_file(
                path_or_fileobj=str(lp),
                path_in_repo=rp,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {rp} (verified 3/3 Tokenization Parity)",
            ),
        )

    print(f"[done] Published live at: https://huggingface.co/{repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
