# When Domain Compression Breaks General Reasoning: An Empirical Post-Mortem of Small-Budget Rust Post-Training (`Motif-Rust-3B v1` & `v2`)

> **Technical Report:** `CAIRN-TR-2026-03B` (Honest Failure Analysis & Lessons Learned)  
> **Organization:** [Cairn Artificial Intelligence](https://cairnlab.cv) · GitHub [`Cairn-Artificial-intelligence`](https://github.com/Cairn-Artificial-intelligence) · Hugging Face [`CairnLab`](https://huggingface.co/CairnLab)  
> **Date:** 2026-12-22  
> **Weights & Artifacts:** [`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b) · [`CairnLab/motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr) · Code [`cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust)

---

## Abstract

Small open-weight language models (`2B–4B`) trained on consumer or free-tier cloud GPUs frequently exhibit a deceptive **benchmark-vs-usability paradox**. In this report, we present a fully transparent empirical post-mortem of our first Rust specialist line, **`Motif-Rust-3B v1`** and its follow-up ablation **`Motif-Rust-3B v2`**, both post-trained from `Qwen/Qwen2.5-Coder-3B-Instruct` using `rustc`/`clippy-driver` compiler-in-the-loop verification.

On narrow, single-function Rust benchmarks, `Motif-Rust-3B v1` achieved genuine, reproducible gains: **`100.0%` (`30/30`) Compile@1 & ClippyClean** and **`86.7%` FP16 / `90.0%` `Q6_K` Pass@1** on 100% blind `nuprl/MultiPL-E humaneval-rs [0..29]` (`+23.4 pp` over non-thinking `Qwen3.5-4B` and `MiniCPM5-2B`), **`68.6%` (`+7.1 pp`)** across full `156/156` `MultiPL-E`, **`66.0%` Raw / `74.0%` +R1** on 100% blind `SYSUSELab/RustEvo2`, and **`61–135 tok/s`** inside a **`4 GB VRAM` laptop GPU (`RTX 3050m`) with `0.0 MiB` Windows Shared GPU spillover**. Yet outside that narrow envelope, the model hit severe walls: only **`9.5%–14.3%` Pass@1** on `250+`-token stateful Systems Rust (`Cairn Systems`), severe degradation into lazy placeholder stubs (`// Add code here`) and upstream vendor identity amnesia (`Alibaba Cloud`) during interactive multi-turn chat, and a **`7/8` blind-metric regression** in our `v2` small-pool repair ablation.

Rather than hiding these failures, we dissect the **five root training mistakes** behind them, prove why `v1` strictly remains the release artifact over `v2`, define the **exact narrow capability envelope** where `Motif-Rust-3B v1` actually excels, and establish our concrete **2026 Thinking-Model Playbook** (`Qwen/Qwen3.5-4B` + `10k+` teacher `<think>` distillation + `75/25` multi-turn/identity replay + **On-Policy Self-Distillation (`OPSD`)** + iterative-length RLVR).

---

## 1. The Paradox: How a Model Can Hit `100%` Compile@1 and Still Fail Real Users

During development of `CAIRN-TR-2026-03`, every automated Rust metric on `Motif-Rust-3B v1` looked strong: compilation climbed to `100.0%` on blind `MultiPL-E`, Clippy cleanliness quadrupled (`9.5% → 38.1%`) on blind Systems Rust, borrow-checker errors dropped `5×` (`23.8% → 4.8%`), and local `Q6_K` inference flew at `61–76 tok/s` inside `3.4 GiB` VRAM.

Then we stress-tested the deployed `v1` model in two realistic ways:
1. **Complex multi-constraint Systems Rust (`Cairn Systems`, 21 blind tasks):** Despite compiling `57.1%` (FP16) to `66.7%` (`Q6_K`) of the time, **`10/21` cleanly compiling solutions failed edge-case unit assertions (`test_fail`)**, pinning 1-shot functional `Pass@1` at `9.5%` (FP16) / `14.3%` (`Q6_K`).
2. **Interactive multi-turn dialogue (Russian HTML5 Canvas Flappy Bird stress test):** Asked to build a single-file Flappy Bird game with a menu across multiple turns, `Motif-Rust-3B v1` collapsed into empty stub functions (`// Добавьте код для Flappy Bird здесь`), lost state between turns, and identified itself as *"created by Alibaba Cloud"*.

Both failures stem from the **same underlying structural causes**. Understanding them quantitatively is essential for any small research lab working under constrained compute.

---

## 2. Experimental Protocol & Zero-Leakage Controls

To ensure every diagnosis in this post-mortem is grounded in uncontaminated measurements:
- **External Standard Benchmark 1 (`nuprl/MultiPL-E humaneval-rs`, `N = 156`):** Partitioned strictly into **100% blind held-out `[0..29]` (`N = 30`)**, **dev checkpoint selection `[30..45]` (`N = 16`)**, and **Stage B RLVR prompt pool `[46..155]` (`N = 110`)**. Stage A SFT never saw any of the 156 tasks.
- **External Standard Benchmark 2 (`SYSUSELab/RustEvo2`, `N = 50`):** 100% blind stdlib API-evolution tasks pre-filtered for `"INCORRECT CODE"` dataset sentinels and verified solvable under local `rustc 1.98.0 --test`.
- **Internal Systems Stress Suite (`Cairn Rust Systems`, `N = 21` blind):** Disjoint from our `41`-task Systems train/dev bank (`33` train / `8` zero-leakage dev in `v2`; `0` overlap with the 21 blind tasks).
- **Consumer Hardware Verification:** Headless `llama-server.exe` (`llama.cpp b13559 CUDA 13.5`, `-ngl 99 -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0`) on Windows 10 `NVIDIA RTX 3050 Laptop GPU (4096 MiB)` polling both `nvidia-smi` Dedicated VRAM and Windows WDDM `\GPU Adapter Memory(*)\Shared Usage` (`Shared Δ < 128 MiB` required for true full-GPU certification), plus byte-exact **`Tokenization Parity` (`3/3 PASS`)**.

---

## 3. Full Quantitative Evidence (`v1` vs `v2` vs Baselines)

### 3.1 Blind FP16 Head-to-Head (`Base` vs `Motif-Rust-3B v1` vs `v2` Ablation)

| Model (`FP16`, 100% Blind Splits) | `MultiPL-E [0..29]` Comp | `MultiPL-E [0..29]` Pass@1 | `MultiPL-E` Clippy | `Systems (21)` Comp | `Systems (21)` Pass@1 | `Systems` +R1 | `Systems` Clippy | `Systems` BC Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` *(non-thinking)* | 70.0% | 46.7% | 70.0% | 19.0% | 9.5% | 9.5% | 9.5% | — |
| `openbmb/MiniCPM5-2B` *(non-thinking)* | 66.7% | 63.3% | 60.0% | 19.1% | 9.5% | 9.5% | 9.5% | 4.8% |
| `Qwen/Qwen3.5-4B` *(non-thinking)* | 83.3% | 63.3% | 83.3% | 23.8% | 14.3% | **28.6%** | 9.5% | 19.1% |
| Base `Qwen2.5-Coder-3B-Instruct` | 86.7% | 76.7% | 70.0% | 28.6% | **19.1%** | 23.8% | 9.5% | 23.8% |
| **`Motif-Rust-3B v1` (Stage B RLVR — Release)** | **100.0%** (`30/30`) | **86.7%** (`26/30`) | **100.0%** (`30/30`) | **57.1%** (`12/21`) | 9.5% (`2/21`) | 23.8% (`5/21`) | **38.1%** (`8/21`) | **4.8%** |
| `Motif-Rust-3B v2` (Systems-Repair Ablation) | 96.7% (`29/30`) | 83.3% (`25/30`) | 93.3% (`28/30`) | 47.6% (`10/21`) | 14.3% (`3/21`) | 19.1% (`4/21`) | 23.8% (`5/21`) | 14.3% |

### 3.2 Full `156/156` `MultiPL-E` & Consumer `RTX 3050m 4 GB` Verification (`v1`)

| Evaluation Axis (`Motif-Rust-3B v1`) | Precision | Comp@1 | Raw Pass@1 | Pass@1+R1 | ClippyClean | Mean Toks | Speed | Peak VRAM | Shared Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full `156/156` `MultiPL-E` (Base → **`v1`**) | FP16 (T4) | `85.9% →` **88.5%** | `61.5% →` **68.6%** | — | `71.8% →` **81.4%** | `109.2 →` **79.4** | 13.5/s | — | — |
| Blind `MultiPL-E [0..29]` (`N=30`) | **`Q6_K` (3050m)** | **100.0%** (`30/30`) | **90.0%** (`27/30`) | — | — | 55.0 | **60.7/s** | `3477 MiB` | **0.0 MiB** |
| Blind `MultiPL-E [0..29]` (`N=30`) | `Q4_K_M` (3050m) | 96.7% (`29/30`) | 83.3% (`25/30`) | — | — | 55.6 | **75.1/s** | `2897 MiB` | **0.0 MiB** |
| Blind `Cairn Systems` (`N=21`) | **`Q6_K` (3050m)** | **66.7%** (`14/21`) | **14.3%** (`3/21`) | — | **38.1%** (`8/21`) | 240.1 | **61.4/s** | `3477 MiB` | **0.0 MiB** |
| Blind `Cairn Systems` (`N=21`) | `Q4_K_M` (3050m) | 42.9% (`9/21`) | 4.8% (`1/21`) | — | 28.6% (`6/21`) | 238.4 | **76.8/s** | `2897 MiB` | **0.0 MiB** |
| Blind `SYSUSELab/RustEvo2` (`N=50`) | **`Q6_K` (3050m)** | **74.0%** (`37/50`) | **66.0%** (`33/50`) | **74.0%** (`37/50`) | — | 46.4 | **61.2/s** | `3467 MiB` | **0.0 MiB** |
| Blind `SYSUSELab/RustEvo2` (`N=50`) | `Q4_K_M` (3050m) | 70.0% (`35/50`) | 62.0% (`31/50`) | 72.0% (`36/50`) | — | 47.7 | **76.3/s** | `2889 MiB` | **0.0 MiB** |

*(Note: `+3.3 pp` [`+1/30` task] between local `Q6_K` `90.0%` and cloud `FP16` `86.7%` reflects greedy tie-breaking variance between `llama.cpp CUDA sm_86` and `PyTorch Turing FP16` kernels, not a claim that quantization creates new knowledge.)*

---

## 4. Forensic Analysis: Five Training Mistakes We Made (and Why They Happened)

### Mistake 1: Selecting a 2024 Non-Thinking Base (`Qwen2.5-Coder-3B-Instruct`) Without `<think>` Reasoning
- **What we did:** We chose `Qwen2.5-Coder-3B-Instruct` because it dominated our **non-thinking** baseline showdown (`76.7%` vs `63.3%` for `Qwen3.5-4B` with thinking disabled).
- **Why it backfired:** `Qwen2.5-Coder-3B-Instruct` has **zero native chain-of-thought (`<think>...</think>`) conditioning**. Without an explicit scratchpad, a `3B` dense model must emit complex lifetime annotations, trait bounds, and stateful invariants (`RingBuffer`, `LruCache`, checked `eval_expr`) in a single left-to-right forward pass.
- **What 2025–2026 literature proves:** Even `VibeThinker-3B` — built on the exact same `Qwen2.5-Coder-3B` weights — only achieved frontier reasoning after **two-stage Full-Parameter SFT on `>5,000`-token teacher reasoning traces** followed by multi-stage RL scaling from **`16K → 32K` context** (costing `~$7,800` at `1.5B` scale). Trying to compete against native 2026 thinking models (`Qwen3.5-4B`, `Nanbeige4.3-3B`, `Gemma 4 E4B`) using a non-thinking 2024 base under free-tier compute is not competitive on multi-step tasks.

### Mistake 2: `v2` Small-Pool Self-Distillation Collapse (`62` Trajectories @ `50%` SFT Replay)
- **What we did:** To break `v1`'s `10/21` cleanly-compiling `test_fail` wall on `Cairn Systems`, we expanded our disjoint Systems bank `20 → 41`, mined **`78` verified trajectories** (`41` direct references + `37` failure → fix pairs generated by `v1 Q6_K` itself; `62` train after excluding `16` dev-split items), and trained `Stage A-v2` (50 steps, warm-started from `v1` LoRA) at a **50% replay ratio** against `Strandset-Rust-v1`.
- **What actually happened (exact numbers from `stage_a_v2_sft/selected_checkpoint.json`):**
  - On zero-leakage Dev (`16` MultiPL-E + `8` Systems), Top-2 LoRA checkpoint merging jumped **`+12.50 pp`**: `step 0 (53.12%) → step 25 (59.38%) → step 50 (62.50%) → merged_top2 (65.62%)`, pushing `me_dev` to `93.75%` and `sys_dev` to `37.5%`. *(In an earlier 100-step Colab run, `step 100` already overfit back down to `53.1%` even while train loss kept dropping to `0.1458`!)*
  - **Yet on 100% blind held-out suites, `v2` regressed on `7` out of `8` metrics:** Blind `MultiPL-E` Pass@1 fell `86.7% → 83.3%` (`100% → 96.7%` Comp, `100% → 93.3%` Clippy); Blind `Cairn Systems` Compile@1 fell `57.1% → 47.6%`, ClippyClean fell `38.1% → 23.8%`, `+R1` fell `23.8% → 19.1%`, and borrow-checker errors **tripled** (`4.8% → 14.3%`). Only FP16 raw Systems Pass@1 nudged from `9.5% → 14.3%` (`+1` task out of `21`), which `v1 Q6_K` already matched.
- **Root cause:** Repeating **`62` narrow trajectories ~3.2× at 50% batch share** — over half of which were **self-mined from the same weak 3B policy** rather than a stronger frontier teacher — reproduced the classic **`Phi-4-mini / LIMO (<1,000 samples)` small-model memorization trap**. Small `3B` LoRAs memorize narrow repair surface forms while forgetting broad compiler/borrow-checker priors.

### Mistake 3: Sparse-Reward Short-Horizon RLVR (`18–25` Steps, `640`-Token Cap, `33` Systems Tasks)
- **What we did:** In `Stage B-v2`, we ran `18` steps × `2` prompts × `G=6` (`216` rollouts) with `v2_pass_focus` (`0.15` compile vs `+0.75` pass tests) at `max_new_tokens=640`.
- **What `stage_b_v2_rlvr/rlvr_metrics.jsonl` shows:**
  - Across steps 1–6, rollout `compile_rate` hovered at `16.7%–33.3%` and `pass_rate` at `0.0%–25.0%`; by steps 17–18, RLVR was visibly recovering (`compile_rate` climbed to `58.3%–66.7%`, `pass_rate` to `25.0%–33.3%`, and Dev rebounded `step 9: 53.1% → step 18: 56.25%`).
  - However, `18` steps across `33` tasks is only half an epoch, and on hard Systems tasks where `0/6` rollouts pass tests, sparse binary outcome RLVR receives **zero pass gradient**. Our **Pass@1 Dev Guard** rightly rejected the intermediate drift and promoted `step 0` (`65.62%`).
- **What 2026 SOTA does instead:** Rather than burning GPU hours on sparse `0/6` GRPO rollouts, **`On-Policy Self-Distillation (OPSD)`** (*Self-Distilled Reasoner*, UCLA/HKU/Meta 2026) and **`Nanbeige4.3-3B` OPD** run the **same model** as student $\pi_{\text{student}}(y \mid x)$ and privileged teacher $\pi_{\text{teacher}}(y \mid x, h)$ (conditioned on a verified reference trace $h$), delivering **dense per-token KL feedback** on every student reasoning step — `5–10×` more sample-efficient than binary GRPO and feasible inside a single `16 GB` GPU.

### Mistake 4: Zero General, Multi-Turn, or Identity Replay ("Domain Compression Amnesia")
- **What we did:** We trained Stage A (`4,000` samples) and Stage B (`110` prompts) exclusively on **single-turn, English-only Rust functions**, explicitly compressing output length (`109.2 → 75.1` tokens, `-31.2%`), with **0% general chat**, **0% multi-turn history**, **0% multilingual/Russian dialogue**, and **0% Cairn Lab identity pairs**.
- **What broke in production:** Outside single-turn Rust prompts, the learned brevity bias caused the model to "save tokens" by emitting **lazy placeholder comments** (`// Добавьте код для Flappy Bird здесь`), broke multi-turn state tracking, and left upstream vendor identity (`Alibaba Cloud`) completely untouched in base weights.
- **What 2026 SOTA requires:** Both `VibeThinker` (Stage 1 general mixture + Phase C Instruct-RL) and `Unsloth`'s 2026 reasoning fine-tuning guidelines confirm that domain reasoning SFT must maintain a **`~75%` reasoning/domain + `~25%` general multi-turn chat / instruction / identity** blend to prevent *"thought degradation"* and dialogue amnesia.

### Mistake 5: Underestimating 4-Bit Quantization Sensitivity on Complex Code (`Q4_K_M` vs `Q6_K`)
- **What we discovered empirically on `RTX 3050m 4 GB`:** While `Q4_K_M` (`1.80 GiB`) retained `96.2%` of FP16 Pass@1 on short `55`-token `MultiPL-E` tasks (`83.3%` vs `86.7%`), it **lost `-14.2 pp` Compile@1 (`57.1% → 42.9%`) and halved Pass@1 (`9.5% → 4.8%`)** on `250+`-token Systems Rust, and trailed `Q6_K` by `-4.0 pp` on `RustEvo2`.
- **Why this lesson matters:** Because `Qwen2.5-Coder-3B` has only **2 KV heads** (`36 KiB/tok` FP16 → `153 MiB` at `8K` in `Q8_0`), **`Q6_K` (`2.36 GiB`) fits 100% on-GPU inside `4 GB VRAM` (`3477 MiB` peak, `0.0 MiB` Windows Shared spillover)** and beats `Q4_K_M` across **all 3 independent benchmarks** (`+6.7 pp` MultiPL-E, `+23.8 pp` Systems Compile, `+4.0 pp` RustEvo2). Blindly shipping `Q4_K_M` as the default on `3B` code models leaves massive quality on the table.

---

## 5. Honest Capability Envelope: Where `Motif-Rust-3B v1` Actually Excels

Scientific honesty cuts both ways. `Motif-Rust-3B v1` is **not** a general chatbot, **not** a web/UI generator, and **not** a substitute for a thinking model on multi-file systems architecture. However, within three specific, verifiable engineering niches on **`4 GB VRAM` consumer laptops**, it performs surprisingly well:

1. **Offline Single-Function Rust Synthesis & IDE Autocompletion (`MultiPL-E` regime):**
   - `100.0%` (`30/30`) Compile@1 and `90.0%` (`27/30`) Pass@1 in `Q6_K` on 100% blind `MultiPL-E [0..29]`; `68.6%` (`+7.1 pp`) on full `156/156`; `61.4–76.4 tok/s` (`Q6_K`) and `76.8–96.7 tok/s` (`Q4_K_M`) with `0.0 MiB` RAM spillover.
2. **Compiler-Guided Automated Repair (`rustc`/`clippy-driver` feedback loops):**
   - On 100% blind `SYSUSELab/RustEvo2` (real Rust stdlib API evolution), 1 turn of `rustc` JSON error feedback lifts `Motif-Rust-3B v1` from **`66.0% → 74.0%` (`+8.0 pp`)** in `Q6_K` (`62.0% → 72.0%`, `+10.0 pp` in `Q4_K_M`).
   - Inside our native Rust workbench **[`Cairn Slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate)** (`1.61 MiB` binary), live `clippy-driver` Auto-Repair with `ngram-simple` prompt-lookup speculation ran at **`135.33 tok/s`** on `RTX 3050m 4 GB` (`3477 MiB`, `0.0 MiB` Shared Δ).
3. **Borrow-Checker Hygiene & Idiomatic Safe-Rust Clippy Cleanup:**
   - Cuts borrow-checker compilation errors (`E0382`, `E0502`, `E0597`, `E0499`) **`5×`** (`23.8% → 4.8%`) and quadruples `0`-warning Clippy-clean synthesis (`9.5% → 38.1%`) with `0%` `unsafe` code.

**Do NOT use `Motif-Rust-3B v1` for:** general multi-turn chat, Russian/multilingual conversation, HTML/CSS/React/game generation, or complex multi-file systems design without external compiler loops.

---

## 6. Engineering Wins That Carry Forward

Even where `v2`'s data recipe failed, three permanent infrastructure advances from `CAIRN-TR-2026-03` carry directly into our next models:
1. **`3.7×` Faster Batched RLVR Rollouts on T4 (`commit 999ee71`):** Switching from batch-1 rollout loops to `num_return_sequences=G` + chunked no-grad prefill for exact `old_lp`/entropy cut T4 step time from **`~350s → ~100s/step`** (`100%` GPU utilization, `8.3 GiB` peak VRAM).
2. **Automatic Pass@1 Dev Checkpoint Guard:** Automatically rejected both `step 100` SFT overfitting (`65.6% → 53.1%`) and noisy 18-step Stage B-v2 RLVR drift, preventing silent checkpoint degradation.
3. **Strict Release Hygiene:** Refusing to ship `v2` despite `+12.5 pp` dev gains because it lost `7/8` blind metrics; mandatory `Tokenization Parity` (`3/3`) and Windows Shared GPU Memory verification.

---

## 7. The Cairn 2026 Playbook: How We Will Build `Motif-4B` on `Qwen/Qwen3.5-4B`

Applying every lesson from this post-mortem, our next generation (**`Motif-4B`**, starting with [`cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui) and unified coding/UI/chat) switches immediately to:

1. **Native `<think>` Apache-2.0 2026 Base (`Qwen/Qwen3.5-4B`):** `3:1 Gated DeltaNet + Partial-RoPE GQA`, only `32 KiB/tok` KV (`4.0 GiB` @ 128K), native `<think>...</think>` reasoning, strong multilingual/Russian capability, commercially permissive Apache-2.0 license, fits `4 GB VRAM` in `Q4_K_M` (`~2.5 GiB`) + `Q8_0` KV.
2. **Frontier-Teacher `<think>` Dataset & Memory-Safe Trainer (`cairn-motif-4b`):** Distilled from verified open reasoning corpora (`KodCode-V1-SFT-R1`, `smoltalk2`, `GrandMaster-PRO-MAX`) rather than `<1,000` self-mined pairs. On 15 GB T4 GPUs, `Qwen3.5-4B`'s `248K` vocabulary breaks standard full-logits cross-entropy (`~9 GiB`), so `cairn-motif-4b` uses a custom **exact 256-token chunked-logits PyTorch + PEFT QLoRA trainer** (`PagedAdamW8bit`, `all-linear` LoRA across all `24` GatedDeltaNet + `8` GQA layers, `7/7` pytest verified).
3. **Mandatory `75 / 25` Anti-Amnesia Blend:** `75%` long `<think>` domain tasks (Web/UI + Code + Rust) + **`25%` multi-turn RU/EN general dialogue + Cairn Lab identity pairs + strict anti-placeholder filtering** (`0` tolerance for `// TODO` / empty stubs).
4. **Stage 2 — `OPSD` (On-Policy Self-Distillation):** Dense per-token KL supervision using the same `Qwen3.5-4B` model conditioned on privileged ground-truth reasoning traces $h$ — fixing the sparse-reward bottleneck of vanilla GRPO inside a single `16 GB` GPU.
5. **Stage 3 — Iterative-Context Deterministic RLVR (`2K → 4K` `<think>`):** Real headless Chrome Playwright (`tsc + Vite + 137 interactive DOM/a11y/contrast/anti-slop checks`, `0.0` reward on any stub/dead handler) + `rustc/clippy-driver`, running on our `3.7×` batched rollout engine.
6. **Hard Blind-Gate Shipping Rule:** Every checkpoint must beat **base `Qwen3.5-4B` with `<think>` enabled** on 100% blind external benchmarks **and** pass interactive multi-turn sanity tests before release.

---

## References

1. **VibeThinker (2025/2026):** *Spectrum-to-Signal Principle (SSP), Two-Stage Long-CoT SFT (`>5K` tok), MGPO, and Instruct-RL on `1.5B/3B` Qwen2.5 bases.*
2. **Nanbeige4 / Nanbeige4.1 / Nanbeige4.3-3B (2025/2026):** *FG-WSD Pretraining, On-Policy Distillation (OPD) with Capability-Aware Filtering, and Two-Stage Complexity-Aware Code RL.*
3. **DeepScaleR-1.5B (2025):** *Iterative Context Lengthening (`8K → 16K → 24K`) for Small-Model Outcome-Based RLVR.*
4. **Self-Distilled Reasoner / OPSD (UCLA, HKU, Meta, 2026):** *On-Policy Self-Distillation via Privileged Ground-Truth Context Conditioning.*
5. **DAPO & Dr.GRPO (2025):** *Clip-Higher, Dynamic Sampling, Unbiased Token-Level Advantage Normalization, and High-Entropy 80/20 Fork Masking.*
6. **Phi-4-mini / LIMO Small-Model Scaling Findings (2025):** *Memorization vs. Generalization Failures of `<1,000`-Sample SFT on `≤4B` Parameters.*
7. **Benchmarks & Data:** `nuprl/MultiPL-E` (`humaneval-rs`), `SYSUSELab/RustEvo2`, `Fortytwo-Network/Strandset-Rust-v1`.
