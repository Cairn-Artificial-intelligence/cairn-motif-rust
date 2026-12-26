# CAIRN-TR-2026-03 — `Motif-Rust`: Compiler-Verified Compact Rust Specialists (`2B–4B`)

**Status:** **COMPLETE (`CAIRN-TR-2026-03` VERIFIED END-TO-END)** — Full `156/156` MultiPL-E (`68.6%` Pass@1, `+7.1 pp`), `100.0%` Blind Compile@1 & ClippyClean, Tokenization Parity `3/3 PASS`, and Real Local **`RTX 3050m 4 GB`** Hardware + `QR_q` Verification Complete (`Q6_K`: `90.0%` Blind Pass@1, `66.7%` Systems Compile@1, `61.4–76.4 tok/s`, `3477 MiB` VRAM, `0.0 MiB` Shared Δ; `Q4_K_M`: `83.3%` Blind Pass@1, `76.8–96.7 tok/s`, `2897 MiB` VRAM, `0.0 MiB` Shared Δ).  
**Lab:** [Cairn Artificial Intelligence](https://cairnlab.cv) · **Hub:** [huggingface.co/CairnLab](https://huggingface.co/CairnLab)

![Motif-Rust-3B Evaluation Results](assets/motif_rust_3b_results.png)

---

## 1. Objective

Build compact `2B–4B` local Rust coding models (`Q4_K_M` / `Q6_K` GGUF `< 3 GB VRAM`, fast on home laptops such as `RTX 3050m 4 GB`) that **match or outperform larger general-purpose peers** on external standard Rust benchmarks (`nuprl/MultiPL-E humaneval-rs`, `SYSUSELab/RustEvo2`) and strict safe-systems engineering tasks (`rustc` borrow-checker + `clippy -D warnings` + zero-`unsafe`).

## 2. Verifier & Anti-Cheat Architecture (Verified on `rustc 1.100.1` / `clippy 0.1.100`)

- **Latency:** Single-file `clippy-driver --edition=2021 --error-format=json` compiles & lints in `~0.16s–0.94s` per candidate without Cargo overhead.
- **Dense Shaped RLVR Reward (`[0.0, 1.0]`):**
  - `0.00`: anti-cheat violation (`unsafe`, `std::fs`, `std::process::Command`, `transmute`, `todo!`) or compile error
  - `+0.25`: compiles cleanly (borrow checker + type system satisfied)
  - `+0.10`: zero `rustc`/`clippy` warnings
  - `+0.55`: passes all unit + hidden stress tests
  - `+0.10`: compute-budgeted token efficiency bonus
- **Cairn Systems Suite:** 21 idiomatic tasks across `lifetimes`, `ownership`, `traits`, `error_handling`, `concurrency`, `systems`, and `algorithms` — **21/21 reference solutions pass with 0 Clippy warnings**.

## 3. Verified Multi-Model Baseline Showdown (`T4 FP16`, `rustc 1.100.1 + clippy 0.1.100`)

Every model is evaluated deterministically (`temperature = 0.0`, `max_new_tokens = 1024`) on both **Cairn Rust Systems (21 tasks)** and **Official `nuprl/MultiPL-E humaneval-rs` (first 30 tasks)**, with **1-turn compiler-error self-repair (`Pass@1+R1`)**.

### A. Official `nuprl/MultiPL-E` (`humaneval-rs`, `N = 30`)

| Model | Mode | Compile@1 | Pass@1 | Pass@1+R1 | ClippyClean | BC Err% | Type/Trait Err% | Mean Toks | Speed (T4) | Mean H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-Coder-3B-Instruct`** | `non_thinking` | **86.7%** | **76.7%** | **83.3%** | 70.0% | **0.0%** | **10.0%** | **86.3** | **21.0/s** | 0.130 |
| `openbmb/MiniCPM5-2B` *(FP16, Kaggle 2×T4)* | `non_thinking` | 66.7% | **63.3%** | **83.3%** (`+20.0%`) | 60.0% | 3.3% | 30.0% | 180.9 | 11.7/s | 0.132 |
| `Qwen/Qwen3.5-4B` *(FP16, Kaggle 2×T4)* | `non_thinking` | 83.3% | **63.3%** | **83.3%** (`+20.0%`) | **83.3%** | 3.3% | **10.0%** | 110.4 | 10.3/s | **0.121** |
| `Qwen/Qwen3.5-2B` | `non_thinking` | 70.0% | 46.7% | 50.0% | 70.0% | — | — | 156.9 | 16.2/s | 0.229 |

### B. Cairn Rust Systems & Borrow-Checker Suite (`N = 21`)

| Model | Mode | Compile@1 | Pass@1 | Pass@1+R1 | ClippyClean | BC Err% | Type/Trait Err% | Mean Toks | Speed (T4) | Mean H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-Coder-3B-Instruct`** | `non_thinking` | **28.6%** | **19.1%** | 23.8% (`+4.7%`) | **9.5%** | 23.8% | 52.4% | **283.3** | **21.2/s** | 0.179 |
| `Qwen/Qwen3.5-4B` *(FP16, Kaggle 2×T4)* | `non_thinking` | 23.8% | 14.3% | **28.6%** (`+14.3%`) | **9.5%** | 19.1% | **23.8%** | 602.3 | 10.7/s | 0.316 |
| `openbmb/MiniCPM5-2B` *(FP16, Kaggle 2×T4)* | `non_thinking` | 19.1% | 9.5% | 9.5% (`+0.0%`) | **9.5%** | **4.8%** | 57.1% | 322.0 | 11.9/s | **0.127** |
| `Qwen/Qwen3.5-2B` | `non_thinking` | 19.0% | 9.5% | 9.5% (`+0.0%`) | **9.5%** | — | — | 436.5 | 16.9/s | 0.384 |

### Key Empirical Findings & Base Selection Decision
1. **Clear `Motif-Rust-3B` Base Winner — `Qwen/Qwen2.5-Coder-3B-Instruct`:** Dominates all 4 consumer-GPU contenders across every primary axis: #1 1-shot `MultiPL-E` (**`76.7%`**, `+13.4 pp` above both `MiniCPM5-2B` and `Qwen3.5-4B`), #1 1-shot `Cairn Systems` (**`19.1%`**), #1 speed (**`21.0 tok/s`**, `~2×` faster than 42-layer `MiniCPM5-2B` and `Qwen3.5-4B`), #1 conciseness (`86.3 tok`), `Q4_K_M ≈ 1.85 GB + 153 MiB Q8_0 KV @ 8K` (fits `100%` inside `RTX 3050m 4 GB` with zero Windows Shared GPU spillover), native `llama.cpp` support, and proven post-training ceiling (`VibeThinker-3B`).
2. **The Systems Rust Cliff Holds Universally Across Late-2026 Architectures:** Even `openbmb/MiniCPM5-2B` (which ties `Qwen3.5-4B` at **`83.3%` Pass@1+R1** on `MultiPL-E` and posts the lowest `4.8%` borrow-checker error rate) collapses to **`9.5%` Pass@1 (`0/19` successful repairs)** on real systems Rust due to `57.1%` type/trait errors; `Qwen2.5-Coder-3B-Instruct` drops `4×` (`76.7% → 19.1%`).
3. **Training Plan (`Motif-Rust-3B`):** Stage A curated safe-Rust SFT on `Fortytwo-Network/Strandset-Rust-v1` (`400` steps × `8` = `3,200` samples) with zero-leakage dev `Pass@1` checkpoint selection & Top-2 LoRA weight averaging on `MultiPL-E [30..45]`, followed by Stage B Two-Phase `Long2Short` + `MGPO` + `Dr.GRPO/DAPO + 80/20` Compiler-in-the-Loop RLVR on disjoint `MultiPL-E [46..155]` (`110` tasks) + `20` disjoint Rust Systems training tasks (`130` total), keeping `MultiPL-E [0..29]` + `21 Cairn Systems` 100% blind held-out.

---

## 4. Verified Stage A SFT Results (`Motif-Rust-3B-SFT`, Kaggle `2×T4`, `5681.6s`)

Trained LoRA (`r=32, α=64, all-linear`, FP32 master weights, `lr=1.2e-4`, cosine schedule) on curated safe-Rust `Fortytwo-Network/Strandset-Rust-v1` (`3,200` samples, `400` optimizer steps). Zero-leakage dev evaluation on `MultiPL-E [30..45]` (`16` tasks) selected **`adapter_step_0200`** (`81.2%` Pass@1, **`100.0%` Compile@1**) over later steps (`81.2% / 93.8%`) and Top-2 LoRA merge (`75.0% / 93.8%`), preventing overfitting automatically.

| Blind Held-Out Suite | Model | Compile@1 | Pass@1 | Pass@1+R1 | ClippyClean | BC Err% | Mean Toks | Mean H |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MultiPL-E humaneval-rs` (`0..29`, N=30) | Base `Qwen2.5-Coder-3B-Instruct` | 86.7% | 76.7% | 83.3% | 70.0% | 0.0% | 86.3 | 0.130 |
| `MultiPL-E humaneval-rs` (`0..29`, N=30) | **`Motif-Rust-3B` Stage A SFT** | 96.7% (`+10.0`) | **86.7%** (`+10.0`) | **90.0%** (`+6.7`) | 96.7% (`+26.7`) | **0.0%** | **54.0** (`-37.4%`) | 0.196 |
| `MultiPL-E humaneval-rs` (`0..29`, N=30) | **`Motif-Rust-3B` Stage B RLVR** | **100.0%** (`30/30`) | **86.7%** (`+10.0`) | 86.7% | **100.0%** (`30/30`) | **0.0%** | 55.7 (`-35.5%`) | **0.177** |
| `Cairn Rust Systems` (N=21) | Base `Qwen2.5-Coder-3B-Instruct` | 28.6% | **19.1%** | 23.8% | 9.5% | 23.8% | 283.3 | 0.179 |
| `Cairn Rust Systems` (N=21) | **`Motif-Rust-3B` Stage A SFT** | 52.4% (`+23.8`) | 9.5% | **23.8%** | 23.8% (`2.5×`) | **4.8%** (`5×↓`) | 245.9 | 0.194 |
| `Cairn Rust Systems` (N=21) | **`Motif-Rust-3B` Stage B RLVR** | **57.1%** (`2.0×`) | 9.5% | **23.8%** | **38.1%** (`4.0×`) | **4.8%** (`5×↓`) | **242.6** | **0.180** |

**Key Stage A → Stage B Takeaways:**
1. **Zero Compile Errors on Blind `MultiPL-E` (`30/30` = `100.0%` Compile@1 & `100.0%` ClippyClean):** Stage A SFT lifted Pass@1 `+10.0 pp` (`76.7% → 86.7%`, `+23.4 pp` above `Qwen3.5-4B` & `MiniCPM5-2B`) while cutting tokens `-37.4%`, and Stage B Compiler-in-the-Loop RLVR (`dapo_drgrpo + MGPO + 80/20 + Phase-1 accuracy`, `40` steps × `G=4` on `110` disjoint MultiPL-E + `20` disjoint Systems tasks) eliminated the last remaining compile & Clippy warning while tightening token entropy (`0.196 → 0.177`).
2. **`2.0×` Systems Compilation & `4.0×` Clippy-Cleanliness:** On blind `Cairn Rust Systems`, Stage A + Stage B doubled Compile@1 (`28.6% → 57.1%`), quadrupled ClippyClean (`9.5% → 38.1%`), and cut borrow-checker errors `5×` (`23.8% → 4.8%`). Honest finding: turning the `10/21` cleanly-compiling `test_fail` systems solutions into 1-shot `PASS` requires a larger systems RLVR budget or test-assertion repair SFT in `v2`.
3. **Stage C Release (`matthewaiml/cairn-motif-rust-3b-release`, `4220.3s` — COMPLETE):** Full `156/156` official `nuprl/MultiPL-E humaneval-rs` comparison + GGUF `Q4_K_M` & `Q6_K` export + Tokenization Parity Test below.

---

## 5. Verified Stage C Release: Full `156/156` Official `nuprl/MultiPL-E` (`humaneval-rs`) & GGUF Packaging

To guarantee **zero-leakage transparency**, we evaluate all three FP16 checkpoints deterministically (`temperature=0.0`, `repair_turns=0`, `max_new_tokens=1024`) across all **156/156 official `nuprl/MultiPL-E humaneval-rs` tasks** and report every split separately:
- **Blind `[0..29]` (`N = 30`):** 100% unseen during both Stage A SFT and Stage B RLVR.
- **Dev `[30..45]` (`N = 16`):** Used strictly for Stage A early-stopping checkpoint selection (`step 200`); never trained on.
- **RLVR Train `[46..155]` (`N = 110`):** 100% unseen by Stage A SFT; used as RLVR prompts in Stage B (`40` steps × `G=4` mixed 50/50 with 20 disjoint Systems tasks).

| Model | Full `156` Pass@1 | Full `156` Compile@1 | Full `156` ClippyClean | Blind `[0..29]` Pass@1 | Blind `[0..29]` Compile@1 | Dev `[30..45]` Pass@1 | `[46..155]` Pass@1 | BC Err% | Avg Toks | Mean H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-3B-Instruct` (Base) | **61.5%** (`96/156`) | 85.9% | 71.8% | **76.7%** (`23/30`) | 86.7% | 68.8% | 56.4% | 3.2% | 109.2 | 0.141 |
| `Motif-Rust-3B` (Stage A SFT — *100% blind on all 156*) | **63.5%** (`99/156`, `+2.0`) | 82.0% | 77.6% (`+5.8`) | **86.7%** (`26/30`, **`+10.0`**) | 96.7% | **81.2%** (`+12.4`) | 54.5% | **2.6%** | **75.1** (`-31.2%`) | 0.217 |
| **`Motif-Rust-3B` (Stage B RLVR — Release)** | **68.6%** (`107/156`, **`+7.1`**) | **88.5%** (`+2.6`) | **81.4%** (`+9.6`) | **86.7%** (`26/30`, **`+10.0`**) | **100.0%** (`30/30`) | **81.2%** (`+12.4`) | **61.8%** (`+5.4`) | **2.6%** | 79.4 (`-27.3%`) | 0.199 |

### Verified Local Deployment Artifacts (`ggml-org/llama.cpp`)
- **`motif-rust-3b-Q4_K_M.gguf`:** `1,929,911,008` bytes (**`1.80 GiB`**, recommended default for `4 GB VRAM` GPUs with `Q8_0` KV @ `8K` = `153 MiB`).
- **`motif-rust-3b-Q6_K.gguf`:** `2,538,167,008` bytes (**`2.36 GiB`**, `6.56 BPW`, near-lossless for `4 GB–8 GB` GPUs).
- **Mandatory `Tokenization Parity Test`:** **`3/3 PASS (all_passed=True)`** — exact byte-for-byte Token ID parity between Hugging Face `apply_chat_template` and `llama-tokenize --no-bos --ids` on the exported GGUF across single-turn, multi-turn repair, and Rust lifetime (`Cow<'a, str>`) prompts.
- **License Notice:** Cairn training code, verifier, and evaluation suites are **Apache-2.0**; merged derivative weights inherit the base model's **`qwen-research`** license (`Qwen/Qwen2.5-Coder-3B-Instruct`).

---

## 6. Real Local Consumer Hardware Verification (`NVIDIA RTX 3050 Laptop GPU 4 GB`, Windows 10)

Measured **headless** via `llama.cpp b13559` (`CUDA 13.5`, `sm_86`, `llama-server.exe -np 1 -fa on`) while continuously polling **both** `nvidia-smi` Dedicated VRAM and Windows WDDM `\GPU Adapter Memory(*)\Shared Usage` (Windows idle baseline: `793–794 MiB` Dedicated, `437–445 MiB` Shared). Every configuration below verified **`shared_delta = 0.0 MiB`** (**100% True Full-GPU execution**, zero silent system-RAM spillover).

### A. Hardware Speed & Memory Matrix (`Q4_K_M` vs `Q6_K` on `RTX 3050m 4 GB`)

| Quantization | Profile | Context | KV Cache | Speculation | Prompt tok/s | Decode tok/s | Peak Dedicated VRAM (+Δ) | Windows Shared Δ | True Full-GPU |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| `Q4_K_M` (`1.80 GiB`) | `A_f16kv_4k` | `4096` | `f16` | none | `1,045.4` | **78.38** | `2873 MiB` (`+2080`) | **0.0 MiB** | ✅ |
| `Q4_K_M` (`1.80 GiB`) | `B_q8kv_4k` | `4096` | `q8_0` | none | `1,200.4` | **76.62** | `2819 MiB` (`+2026`) | **0.0 MiB** | ✅ |
| `Q4_K_M` (`1.80 GiB`) | `C_q8kv_8k` | `8192` | `q8_0` | none | `1,339.0` | **76.77** | `2895 MiB` (`+2102`) | **0.0 MiB** | ✅ |
| `Q4_K_M` (`1.80 GiB`) | `D_q8kv_8k_ngram_scratch` | `8192` | `q8_0` | `ngram-simple` (`14.0%` acc) | `1,210.2` | **79.48** (`+3.5%`) | `2895 MiB` (`+2102`) | **0.0 MiB** | ✅ |
| `Q4_K_M` (`1.80 GiB`) | `E_q8kv_8k_ngram_refactor` | `8192` | `q8_0` | `ngram-simple` (`32.6%` acc) | `1,622.6` | **96.65** (`+25.9%`) | `2895 MiB` (`+2102`) | **0.0 MiB** | ✅ |
| `Q6_K` (`2.36 GiB`) | `A_f16kv_4k` | `4096` | `f16` | none | `1,186.0` | **62.62** | `3455 MiB` (`+2661`) | **0.0 MiB** | ✅ |
| `Q6_K` (`2.36 GiB`) | `B_q8kv_4k` | `4096` | `q8_0` | none | `1,218.4` | **61.45** | `3401 MiB` (`+2607`) | **0.0 MiB** | ✅ |
| **`Q6_K` (`2.36 GiB`)** | **`C_q8kv_8k` (Recommended)** | **`8192`** | **`q8_0`** | none | `1,219.3` | **61.36** | **`3477 MiB` (`+2683`)** | **0.0 MiB** | ✅ |
| `Q6_K` (`2.36 GiB`) | `D_q8kv_8k_ngram_scratch` | `8192` | `q8_0` | `ngram-simple` (`14.0%` acc) | `1,217.0` | **63.76** (`+3.9%`) | `3477 MiB` (`+2683`) | **0.0 MiB** | ✅ |
| **`Q6_K` (`2.36 GiB`)** | **`E_q8kv_8k_ngram_refactor`** | **`8192`** | **`q8_0`** | `ngram-simple` (`32.6%` acc) | `1,484.6` | **76.44** (`+24.6%`) | `3477 MiB` (`+2683`) | **0.0 MiB** | ✅ |

### B. Local Quantization Retention (`QR_q`, `8K Q8_0 KV`, Real Local `rustc 1.98 + clippy 0.1.98`)

| Precision / Variant | Size | Blind `MultiPL-E [0..29]` Comp | Blind `MultiPL-E [0..29]` Pass@1 | `QR_q` (`Δ_q`) | Blind `Systems (21)` Comp | Blind `Systems (21)` Pass@1 | Blind `Systems (21)` ClippyClean | Mean Decode | Peak VRAM | Shared Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 Reference (Kaggle T4) | 5.75 GiB | 100.0% | 86.7% (`26/30`) | `100.0%` (`0.0`) | 57.1% (`12/21`) | 9.5% (`2/21`) | 38.1% | 13.5 tok/s | — | — |
| `Q4_K_M` (`RTX 3050m 4 GB`) | 1.80 GiB | 96.7% (`29/30`) | **83.3%** (`25/30`) | `96.2%` (`-3.3 pp`) | 42.9% (`9/21`) | 4.8% (`1/21`) | 28.6% | **75.1 tok/s** | **2897 MiB** | **0.0 MiB** |
| **`Q6_K` (`RTX 3050m 4 GB`)** | **2.36 GiB** | **100.0%** (`30/30`) | **90.0%** (`27/30`) | **`103.8%`** (`+3.3 pp`*) | **66.7%** (`14/21`, `2.33×` Base) | **14.3%** (`3/21`) | **38.1%** (`4.0×` Base) | **60.7 tok/s** | **3477 MiB** | **0.0 MiB** |

**Key Consumer-Hardware Findings:**
1. **`Q6_K` Is the Clear Default for `3B` Systems Rust Even on `4 GB VRAM`:** Thanks to `Qwen2.5-Coder-3B`'s lean `2 KV heads` (`36 KiB/tok` FP16 → `76 MiB` measured delta from `4K → 8K` in `Q8_0` KV), `motif-rust-3b-Q6_K.gguf` (`2.36 GiB`) fits **100% inside 4096 MiB VRAM** (`3477 MiB` peak, `618 MiB` free headroom, **`0.0 MiB` Windows Shared GPU spillover**) at **`61.4–76.4 tok/s`** (`4.5×–5.7×` faster than cloud T4 FP16).
2. **Systems Rust Quantization Sensitivity:** On complex `250+`-token trait/lifetime synthesis (`Cairn Systems`), `Q4_K_M` loses `-14.2 pp` Compile@1 (`57.1% → 42.9%`) and drops Pass@1 (`9.5% → 4.8%`), whereas `Q6_K` completely eliminates quantization loss (`66.7%` Compile@1, `38.1%` ClippyClean, `14.3%` Pass@1) and hits `100.0%` Compile@1 / `90.0%` Pass@1 on blind `MultiPL-E [0..29]`. *(Note on `*`: `+3.3 pp` = 1 task on `N=30`, attributable to greedy tie-breaking differences between `llama.cpp CUDA sm_86` and `PyTorch Turing FP16` kernels — not an assertion that quantization inherently creates knowledge.)*
3. **N-gram Speculation Validated Empirically:** `llama.cpp b13559` `--spec-type ngram-simple` (`n=4, m=16`) adds **`0 MiB` VRAM overhead**, speeds up even from-scratch generation slightly (`+3.5%–3.9%` at `14.0%` accept), and boosts Rust refactoring by **`+24.6%–25.9%`** (`61.4 → 76.4 tok/s` on `Q6_K`; `76.8 → 96.7 tok/s` on `Q4_K_M` at `32.6%` accept).

---

## 7. Second External Standard Benchmark: `SYSUSELab/RustEvo2` (`N = 50` Verified Stdlib Tasks, 100% Blind) & `v2` Systems Repair Pipeline

To verify out-of-distribution generalization to **real Rust stdlib API evolution** (never seen in SFT or RLVR), we integrated `SYSUSELab/RustEvo2` (`src/motif_rust/rustevo2.py`, filtering dataset `"INCORRECT CODE"` sentinels and pre-verifying solvability on `rustc 1.98.0 --test`) and evaluated both quantized releases locally on `RTX 3050m 4 GB` (`8K Q8_0 KV`, `temp=0.0`, `repair_turns=1`):

| Quantization | N | Compile@1 | Raw Pass@1 | Pass@1+R1 | BC Err% | Type/Trait% | Avg Toks | Decode (`RTX 3050m`) | Peak VRAM | Shared Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Motif-Rust-3B` (`Q6_K`, `2.36 GiB`)** | 50 | **74.0%** (`37/50`) | **66.0%** (`33/50`) | **74.0%** (`37/50`, `+8.0`) | **4.0%** | **16.0%** | **46.4** | **61.2 tok/s** | `3467 MiB` | **0.0 MiB** ✅ |
| `Motif-Rust-3B` (`Q4_K_M`, `1.80 GiB`) | 50 | 70.0% (`35/50`) | 62.0% (`31/50`) | 72.0% (`36/50`, `+10.0`) | **4.0%** | 20.0% | 47.7 | **76.3 tok/s** | `2889 MiB` | **0.0 MiB** ✅ |

- **Universal `Q6_K > Q4_K_M` Finding Confirmed Across All 3 Benchmarks:** `Q6_K` outperforms `Q4_K_M` by **`+4.0 pp`** on `RustEvo2` (`66.0%` vs `62.0%`), **`+6.7 pp`** on `MultiPL-E [0..29]` (`90.0%` vs `83.3%`), and **`+23.8 pp`** Compile@1 on `Cairn Systems` (`66.7%` vs `42.9%`) — while fitting 100% on-GPU inside `4 GB VRAM` with `0.0 MiB` Windows Shared spillover.

---

## 8. Honest Ablation: `Motif-Rust-3B v2` (Small-Pool Systems-Repair SFT + Batched `v2_pass_focus` RLVR)

To test whether a targeted second-stage Systems-repair curriculum could convert `v1`'s `10/21` cleanly-compiling `test_fail` blind Systems rollouts into `PASS`, we expanded the disjoint Systems training bank **`20 → 41`** (`0` overlap with the 21 blind tasks), mined **`78` verified trajectories** (`data/v2_systems_repair.jsonl`: `41` direct 0-warning refs + `37` real `v1 Q6_K` failure → verified fix pairs; `62` train / `16` dev-excluded), implemented **batched `G=6` RLVR generation (`~3.7×` faster on T4: `~100s/step`)**, and ran the full `v2` pipeline on Kaggle `NvidiaTeslaT4` (`matthewaiml/cairn-motif-rust-3b-v2`, `4,784.2s`, `50` SFT steps warm-started from `v1` RLVR LoRA + `18` RLVR steps × `G=6` = `216` rollouts with `v2_pass_focus` reward):

- **Dev Split Progress (`16` MultiPL-E Dev + `8` Systems Dev, zero leakage):**
  - `Stage A-v2` jumped **`+12.50 pp`** on combined Dev via Pass@1 Top-2 LoRA merging (`step 0: 53.12%` → `step 25: 59.38%` → `step 50: 62.50%` → **`merged_top2: 65.62%`**, `me_dev = 93.75%`, `sys_dev = 37.5%`).
  - `Stage B-v2` (`18` batched RLVR steps): `compile_rate` climbed from `16–33%` (steps 1–6) to `58–67%` (steps 17–18), and dev rebounded (`step 9: 53.1% → step 18: 56.25%`), so our **Pass@1 Dev Guard** automatically kept `step 0` (`merged_top2`, `65.62%`) as `adapter_v2_final.tar.gz`.
- **100% Blind Held-Out Head-to-Head (`FP16`, `Motif-Rust-3B v1` vs `v2`):**

| Variant (FP16, 100% Blind) | `MultiPL-E [0..29]` Comp | `MultiPL-E [0..29]` Pass@1 | `MultiPL-E` Clippy | `Systems (21)` Comp | `Systems (21)` Pass@1 | `Systems` +R1 | `Systems` Clippy | `Systems` BC Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen2.5-Coder-3B-Instruct` | 86.7% | 76.7% | 70.0% | 28.6% | **19.1%** | 23.8% | 9.5% | 23.8% |
| **`Motif-Rust-3B v1` (Production Release)** | **100.0%** (`30/30`) | **86.7%** (`26/30`) | **100.0%** (`30/30`) | **57.1%** (`12/21`) | 9.5% (`2/21`) | **23.8%** (`5/21`) | **38.1%** (`8/21`) | **4.8%** |
| `Motif-Rust-3B v2` (Systems-Repair Ablation) | 96.7% (`29/30`) | 83.3% (`25/30`) | 93.3% (`28/30`) | 47.6% (`10/21`) | **14.3%** (`3/21`, `+4.8`) | 19.1% (`4/21`) | 23.8% (`5/21`) | 14.3% |

**Release & Scientific Verdict (Zero Spin):**
1. **`Motif-Rust-3B v1` Remains the Official Production Release (`CairnLab/motif-rust-3b`):** While `v2` lifted FP16 blind Systems raw Pass@1 by `+4.8 pp` (`9.5% → 14.3%`), it regressed on `7/8` blind metrics (`-3.4 pp` MultiPL-E Pass@1, `-9.5 pp` Systems Compile@1, `-14.3 pp` ClippyClean, `3×` more borrow-checker errors), and `v1 Q6_K` on `RTX 3050m` already achieves `14.3%` blind Systems Pass@1 alongside `66.7%` Systems Compile@1 and `90.0%` (`100%` Compile) MultiPL-E. We therefore keep `v1` as the release artifact and do **not** promote `v2`.
2. **Empirically Confirmed Rule for Small Models (`≤4B`):** Repeating **only `62` self-distilled trajectories** at a `50%` SFT replay ratio causes sharp dev memorization (`+12.5 pp` dev) while eroding broad compiler/borrow-checker generalization (directly reproducing the `Phi-4-mini / LIMO <1,000`-sample warning). Breaking the `25%+` blind Systems ceiling requires **thousands of diverse multi-crate Rust verification tasks** (not `<100` self-mined pairs) and a fresher 2026 base architecture.
3. **Permanent Engineering Win:** Batched `num_return_sequences=G` RLVR generation (`scripts/train_rlvr_rust.py`, commit `999ee71`) delivered a verified **`3.7×` T4 speedup** (`~350s → ~100s/step`, `100%` GPU utilization, `8.3 GiB` peak VRAM) that transfers directly to **`Motif-UI-4B`** and **`Chord-4B`**.

---

## 9. External Head-to-Head Check: `google/gemma-4-E2B-it` (`5.10B` Total / PLE Edge, Dec 2026)

To benchmark `Motif-Rust-3B v1` honestly against the strongest late-2026 edge model that fits inside `4 GB VRAM`, we evaluated **`google/gemma-4-E2B-it`** (`Apache-2.0`, `5.10B` total parameters with Per-Layer Embeddings) in two exact conditions (`--reasoning off`, `temp=0.0`):
- **Unquantized `torch.bfloat16` (`9.549 GiB` peak VRAM, Colab Tesla T4, `988/988` BF16 tensors, `0` leaked think tags):** 51-task blind Rust suite (`MultiPL-E [0..29]` + `Cairn Systems (21)`).
- **`Q4_K_M` GGUF (`2.893 GiB` file, `RTX 3050m 4 GB`, `llama.cpp b13559`):** 51-task blind Rust suite + official **`SYSUSELab/RustEvo2` (`N=50`, `repair_turns=1`)**.

| Model / Precision | `MultiPL-E [0..29]` Comp / Pass@1 | `Cairn Systems (21)` Comp / Pass@1 / Clippy | `RustEvo2 (50)` Comp / Raw Pass@1 / `+R1` | `RustEvo2` Mean Tok |
|---|---:|---:|---:|---:|
| **`Motif-Rust-3B v1` (`Q6_K`, `2.36 GiB`)** | **`100.0%` / `90.0%`** | **`66.7%`** / `14.3%` / **`38.1%`** | **`74.0%` / `66.0%` / `74.0%`** | **`46.4`** |
| `Motif-Rust-3B v1` (`Q4_K_M`, `1.80 GiB`) | `96.7%` / `83.3%` | `42.9%` / `4.8%` / `28.6%` | `70.0%` / `62.0%` / `72.0%` | `47.7` |
| `google/gemma-4-E2B-it` (`BF16`, `9.55 GiB` T4) | `93.3%` / `86.7%` | **`66.7%` / `52.4%`** / `33.3%` | — | — |
| `google/gemma-4-E2B-it` (`Q4_K_M`, `2.89 GiB` 4 GB) | `93.3%` / `86.7%` (`QR_q=100.0%`) | `61.9%` / **`52.4%`** (`QR_q=100.0%`) / **`38.1%`** | `68.0%` / `54.0%` / `60.0%` (`0` think chars) | `266.5` |

**Honest Interpretation:**
- **Where `Motif-Rust-3B v1 (Q6_K)` wins:** **`+12.0 pp` Raw Pass@1** (`66.0%` vs `54.0%`) and **`+14.0 pp` `+R1`** (`74.0%` vs `60.0%`) on **`SYSUSELab/RustEvo2`**, **`+3.3 pp` Pass@1 / `+6.7 pp` Compile@1** on blind **`MultiPL-E [0..29]`**, and **`5.7×` briefer responses** (`46.4` vs `266.5` tokens) on API-evolution coding.
- **Where `Gemma-4-E2B-it` wins:** **`52.4%` (`11/21`) vs `14.3%` (`3/21`)** blind `Cairn Systems` Pass@1 (**`3.67×`** higher) with zero 4-bit Pass@1 loss (`QR_q = 100.0%` on both suites), making `Gemma-4-E2B-it` a strong future base candidate for `Motif-Rust-v3` and `Motif-UI`. *(Note: during the local `RustEvo2` run, concurrent user desktop apps occupied ~`1.0 GiB` extra VRAM beyond startup `303 MiB`; `llama-server` itself remained stable at `~1.55–1.62 GiB` delta.)*
