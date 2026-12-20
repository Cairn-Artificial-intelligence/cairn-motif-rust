# CAIRN-TR-2026-03 — `Motif-Rust`: Compiler-Verified Compact Rust Specialists (`2B–4B`)

**Status:** Active (Verifier Verified Locally · Multi-Model Baseline Showdown Initiated)  
**Lab:** [Cairn Artificial Intelligence](https://cairnlab.cv) · **Hub:** [huggingface.co/CairnLab](https://huggingface.co/CairnLab)

---

## 1. Objective

Build genuinely surprising `2B–4B` local Rust coding models (`Q4_K_M` GGUF `< 3 GB VRAM`, fast on home laptops) that **match or outperform significantly larger general-purpose peers** on external standard Rust benchmarks (`nuprl/MultiPL-E humaneval-rs`, `SYSUSELab/RustEvo2`) and strict safe-systems engineering tasks (`rustc` borrow-checker + `clippy -D warnings` + zero-`unsafe`).

## 2. Verifier & Anti-Cheat Architecture (Verified on `rustc 1.98.0` / `clippy 0.1.98`)

- **Latency:** Single-file `clippy-driver --edition=2021 --error-format=json` compiles & lints in `~0.16s–0.94s` per candidate without Cargo overhead, parallelized across CPU threads.
- **Dense Shaped RLVR Reward (`[0.0, 1.0]`):**
  - `0.00`: anti-cheat violation (`unsafe`, `std::fs`, `std::process::Command`, `transmute`, `todo!`) or compile error
  - `+0.25`: compiles cleanly (borrow checker + type system satisfied)
  - `+0.10`: zero `rustc`/`clippy` warnings
  - `+0.55`: passes all unit + hidden stress tests
  - `+0.10`: compute-budgeted token efficiency bonus
- **Cairn Systems Suite:** 21 idiomatic tasks across `lifetimes`, `ownership`, `traits`, `error_handling`, `concurrency`, `systems`, and `algorithms` — **21/21 reference solutions pass with 0 Clippy warnings**.

## 3. Baseline Showdown Results *(Populating Live)*

Benchmarking compact local candidates (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen2.5-Coder-3B-Instruct`, `google/gemma-4-E2B-it`) head-to-head on:
1. **Cairn Systems & Borrow-Checker Suite (21 tasks)**
2. **Official `nuprl/MultiPL-E` (`humaneval-rs`)**
with both **1-shot (`Pass@1`)** and **1-turn compiler-error self-repair (`Pass@1+R1`)**.

*(Tables will be populated automatically from `artifacts/*/summary.json` after the first autonomous Colab `T4` showdown completes.)*
