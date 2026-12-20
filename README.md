# Cairn `Motif-Rust` (`CAIRN-TR-2026-03`)

> **Compact Local Rust Specialist (`2B–4B`) engineered to punch far above its weight class on real consumer hardware (`4 GB – 8 GB VRAM`).**

[![Lab](https://img.shields.io/badge/Lab-Cairn%20AI-111111?style=flat-square)](https://cairnlab.cv)
[![Hub](https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=flat-square)](https://huggingface.co/CairnLab)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

## Why `Motif-Rust`?

Standard `2B–4B` local models routinely choke on Rust's strict compiler: moved values (`E0382`), mutable/immutable alias conflicts (`E0502`), explicit lifetimes (`E0597`), generic trait bounds (`E0277`), and non-idiomatic Clippy lints.

**`Motif-Rust`** attacks this head-on with three engineering pillars:
1. **Sub-Second Compiler-in-the-Loop Verifier (`src/motif_rust/verifier.py`):** Runs real `clippy-driver` / `rustc --edition=2021 --error-format=json` (~`0.16s` per sample), parses structured borrow-checker & type-system error codes, statically rejects `unsafe`/cheating, and computes a dense `[0.0, 1.0]` RLVR reward (`compile + clippy-clean + tests + token budget`).
2. **Honest Dual-Tier Evaluation:**
   - **External Standard Benchmark:** Official [`nuprl/MultiPL-E`](https://huggingface.co/datasets/nuprl/MultiPL-E) (`humaneval-rs`, 156 tasks).
   - **Cairn Rust Systems & Borrow-Checker Suite:** 21 idiomatic systems tasks (`lifetimes 'a`, `Cow<'a, str>`, `split_at_mut`, custom `Error`/`Display`/`?`, `std::thread::scope`, `RingBuffer`, arena `LruCache`, `Trie`, `Dsu`, `eval_expr` with checked arithmetic) — all 21 reference solutions verified `0`-warning clean under `rustc 1.98` + `clippy 0.1.98`.
3. **2-Stage High-Leverage Post-Training + Local Consumer Deployment:**
   - **Stage A (Curated SFT):** Streaming SFT on high-signal Rust engineering tasks (`code_generation`, `bug_detection`, `code_review`, `code_refactoring`, `code_optimization`) from Apache-2.0 [`Fortytwo-Network/Strandset-Rust-v1`](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1).
   - **Stage B (Compiler-Verified RLVR):** `SAPO` / `Dr.GRPO + DAPO + 80/20 High-Entropy Mask` directly optimizing real `rustc` + `clippy` + test outcomes + 1-turn compiler-error self-repair.
   - **Stage C (Home GPU Packaging):** Exported to `GGUF` (`Q4_K_M`, `Q6_K`, `Q8_0`) + `Ollama Modelfile` verified on a real `4 GB VRAM` laptop GPU (`RTX 3050m`).

## Quickstart

```bash
# Run real rustc + clippy-driver unit tests locally (all 21 reference solutions + E0382/E0502/MultiPL-E checks)
PYTHONPATH=src pytest -v

# Autonomous baseline showdown on Google Colab T4 (zero queue via WSL2 colab CLI)
python scripts/cloud_run.py --cloud colab --gpu T4 --job-name rust-baseline-v1 eval \
  --models Qwen/Qwen3.5-2B Qwen/Qwen2.5-Coder-3B-Instruct \
  --suite both --limit 30 --repair-turns 1
```

## Reports
- Human-readable Technical Report: [`REPORT.md`](REPORT.md) (`CAIRN-TR-2026-03`)
- Machine-readable JSON for `cairnlab.cv`: [`report.json`](report.json)
