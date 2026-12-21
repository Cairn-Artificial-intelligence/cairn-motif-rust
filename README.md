# Cairn `Motif-Rust` (`CAIRN-TR-2026-03`)

> **Compact Local Rust Specialist (`2B–4B`) engineered to punch far above its weight class on real consumer hardware (`4 GB – 8 GB VRAM`).**

[![Lab](https://img.shields.io/badge/Lab-Cairn%20AI-111111?style=flat-square)](https://cairnlab.cv)
[![Hub](https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=flat-square)](https://huggingface.co/CairnLab)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

![Motif-Rust-3B Evaluation Results](assets/motif_rust_3b_results.png)

## Verified Headline Results (`Motif-Rust-3B`, `CAIRN-TR-2026-03`)

- **Full `156/156` Official `nuprl/MultiPL-E` (`humaneval-rs`, FP16, `repair=0`):** **`68.6%` Pass@1** (`+7.1 pp` vs Base `Qwen2.5-Coder-3B-Instruct` `61.5%`), **`88.5%` Compile@1**, **`81.4%` ClippyClean** (`+9.6 pp`), **`-27.3%` fewer tokens** (`109.2 → 79.4`).
- **100% Blind `MultiPL-E [0..29]` (`N = 30`):** **`86.7%` Pass@1** (`+10.0 pp` vs Base, `+23.4 pp` vs `Qwen3.5-4B` & `MiniCPM5-2B`), **`100.0%` (`30/30`) Compile@1 & ClippyClean**.
- **100% Blind `Cairn Rust Systems` (`N = 21`):** **`2.0×` Compile@1** (`28.6% → 57.1%`), **`4.0×` ClippyClean** (`9.5% → 38.1%`), **`5×` fewer borrow-checker errors** (`23.8% → 4.8%`).
- **4 GB VRAM Consumer Verification (`NVIDIA RTX 3050m 4 GB`, Windows 10, `llama.cpp b13559 CUDA 13.5`, `Tokenization Parity 3/3 PASS`, `0.0 MiB` Windows Shared GPU spillover):**
  - **`Q6_K` (`2.36 GiB`, Recommended Quality Default):** **`90.0%`** Blind `MultiPL-E [0..29]` Pass@1 (`100.0%` Compile@1, `QR_q = 103.8%`), **`66.7%`** Blind Systems Compile@1 (`2.33×` Base), **`66.0%` Raw / `74.0%` +R1** Blind `SYSUSELab/RustEvo2 (50)`, **`61.4 tok/s`** (`76.4 tok/s` refactoring w/ `ngram-simple`), `3477 MiB` Peak VRAM (`+2683 MiB` Δ, `0.0 MiB` Shared Δ).
  - **`Q4_K_M` (`1.80 GiB`, Ultra-Light / Multitasking):** **`83.3%`** Blind `MultiPL-E [0..29]` Pass@1 (`96.7%` Compile@1, `QR_q = 96.2%`), **`62.0%` Raw / `72.0%` +R1** Blind `RustEvo2 (50)`, **`76.8 tok/s`** (`96.7 tok/s` refactoring w/ `ngram-simple`), `2897 MiB` Peak VRAM (`+2104 MiB` Δ, `0.0 MiB` Shared Δ).
- **Honest `v2` Ablation Result:** Small-pool (`62` self-mined Systems trajectories @ 50% SFT replay + `18×G=6` batched RLVR, `3.7×` T4 speedup) lifted FP16 blind Systems Pass@1 (`9.5% → 14.3%`) and Dev (`+12.5 pp`), but regressed on `7/8` blind metrics (`MultiPL-E` `86.7% → 83.3%`, Systems Comp `57.1% → 47.6%`, BC Err `4.8% → 14.3%`). **`v1` strictly remains the production release** — see Section 8 of [`REPORT.md`](REPORT.md).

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
