# Qwen3.8-27B · GDN-Super-RCO

**Orthogonal Gated-DeltaNet RL, Norm-Preserving Biprojected Abliteration, and 11.20 GiB DP-Optimal Mixed-Precision Quantization for Hybrid Linear/Full-Attention 27B Models**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Flagship v4](https://img.shields.io/badge/HuggingFace-RCOv4_11.2GiB-yellow.svg)](https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF)
[![HF Abliterated v4](https://img.shields.io/badge/HuggingFace-RCOv4_Abliterated_11.2GiB-orange.svg)](https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen3.8--27B-purple.svg)](https://huggingface.co/Qwen/Qwen3.8-27B)

---

## Prebuilt Weights & Model Cards

| Release | Size | Format | Hugging Face Repository |
|---|---:|---|---|
| **RCOv4 Flagship (Standard)** | **11.200 GiB** (`3.57 bpw`) + `141 MiB` standalone RL LoRA | GGUF (`851` tensors, `449 F32`, zero 1/2-bit) | [`AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF`](https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF) |
| **RCOv4.1 Abliterated (`noIQ2`, Variant C)** | **11.200 GiB** (`3.57 bpw`) + `imatrix` + `.pt` recipe | GGUF (`851` tensors, `449 F32`, zero 1/2-bit, `48/48` `ssm_out` at `IQ3_XXS`) | [`AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF) |
| **Base Model** | 50.10 GiB (BF16) | Safetensors / GGUF | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |
| **Merged Super-Adapter** | 912 MiB (`256` attn/FFN modules) | PEFT / F16 GGUF LoRA | [`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) |

> **Note on the "RCO" Name:** Inspired by **RCO (Riemannian Constrained Optimization)** from ISTA-DASLab's [GSQ-RCO](https://github.com/IST-DASLab/RCO) mixed-precision framework (budget-constrained sensitivity-aware bit allocation). These `RCOv4-DP` builds do *not* run ISTA-DASLab's Riemannian solver; they pair sensitivity pinning with `llama.cpp`'s exact dynamic-programming knapsack allocator (`llama-quantize --target-size 11.2g` calibrated on the `1,251`-chunk `imatrix_unsloth.gguf`, with full `IQ1_*`/`IQ2_*` exclusion).

---

## Key Research Findings

1. **Adapting Only `0.275%` of Parameters (48 GDN Layers) Yields `+14.14 pp` on GPQA Diamond (`p = 2.46e-7`):**
   `Qwen/Qwen3.8-27B` (26.90B params) uses a 64-layer `3:1` hybrid layout: **48 Gated DeltaNet (GDN) linear-attention layers** and **16 Full-Attention layers**. Merging `super-adapter` (256 attention/FFN modules) and running **28 cycles of on-policy GDN-only RL strictly on the 240 untouched GDN linear projections** (`74.07M` params = `0.275%`, zero overlap -> `496/496` full coverage; S3 checkpoint ran `ppo_epochs=1` full-batch REINFORCE + `Q8_0→BF16` TIS/MIS, while released code also supports multi-minibatch SAPO) lifts **GPQA Diamond (full 198)** from **`60.10%` -> `74.24%`** (`+14.14 pp`, `+30/-2` discordant pairs, paired exact McNemar `p = 2.46e-7`), **HumanEval+ (full 164)** to **`91.46%`** (`150/164`), and **IFBench Think-ON (full 300)** to **`75.33% / 78.33%`** — requiring **only `4.77h`** of cycle time on a single A100-80GB.
2. **Mechanistic Root Cause — Recurrence-Loop Truncation, Not Missing Knowledge:**
   Across all evaluated models (from `Base_11.2G` to `S3_GDN_SAPO_Q8_0` and `RCOv4_Abliterated_noIQ2`), **conditional accuracy on non-truncated GPQA chains is flat at `94.19%–96.43%`**. Even at `3.57 bpw`, `Qwen3.8-27B` already possesses the PhD-level scientific knowledge; baseline accuracy collapses because **recurrent state drift / runaway `<think>` loops inside the 48 GDN layers** cause **`37.4%`** of prompts to exhaust the 16K token budget without emitting a final answer. GDN-only RL + Dynamic Rollout Editing (DRE) slashes GPQA truncation from **`37.4% -> 22.2%`** (`-2,355` average tokens) and halves `Q8_0` IFBench truncation (`10.33% -> 5.00%`) without touching the frozen attention/FFN weights.
3. **Zero Reasoning Loss at `11.20 GiB` vs. `2.4×` Larger `Q8_0` + Perfect `32K` NIAH + Honest F32-Gate-Pinning Ablation:**
   DP-optimal mixed-precision allocation (`llama-quantize --target-size 11.2g`, zero 1/2-bit tensors) preserves full reasoning and long-context recall: `RCOv4_11.2G` (`11.20 GiB`) matches its `26.70 GiB` `S3_GDN_SAPO_Q8_0` parent on GPQA Diamond (**`74.24%` vs `73.74%`**, `+0.51 pp`, `p = 1.00`), HumanEval+ (**`91.46%` vs `89.63%`**), and scores **`60/60 (100.0%)`** on `4K–32K` Multi-Needle NIAH while beating un-RL'd `Base_Super_Q8_0` (`26.70 GiB`) by **`+7.07 pp` (`p = 0.0161`)** and fitting comfortably in **16 GB VRAM** (`133–156 tok/s` avg / `175–217 tok/s` code with `DFlash Q4_0` on RTX 5080). Crucially, our controlled **F32-Gate-Pinning Ablation** (`Base_11.2G_unpinned`, `353 F32` vs `Base_11.2G`, `449 F32`) shows that unpinning the 96 linear GDN gates (`ssm_alpha`/`ssm_beta`) actually *improves* WikiText-2 BF16 KLD by **`-0.00318 nats`** (`0.07384` vs `0.07702`) while tying **`60/60 (100.0%)`** on `4K–32K` NIAH — proving `llama.cpp`'s default `144` non-linear SSM/Conv1D `F32` tensors already safeguard GDN recurrence stability, and manual linear-gate pinning is neutral/unnecessary at `11.20 GiB`.
4. **GDN-Safe, Ultra-Low-KLD Abliteration (`Variant C`, v4.1 `noIQ2`) Verified End-to-End at `2048`-Tok, `32K` Context & Full 962-Prompt Canonical Suite:**
   Running 120-trial multivariate Optuna TPE strictly on residual-stream write matrices (`48 ssm_out + 16 attn_output + 64 ffn_down`; all GDN state/recurrence gates untouched) with column-norm-preserving biprojected rank-1 anti-refusal reflection (`col_norm`, `w ≈ 1.36`, raised-cosine schedule `L=[14, 50, 58]`, `90` modified tensors) drops boilerplate dual-mode refusal on strictly held-out test prompts from **`96.88% -> 6.25%`** at **`0.0095 nats`** 32-tok BF16 KLD (short `256`-tok Think probe) and — on the **real quantized `11.20 GiB` `noIQ2` GGUF at `2048`-token Think budget (`0.0%` truncation!)** — cuts dual refusal from **`98.44% -> 15.62%`** (`3.12%` No-Think, **`10.94%` [7/64] final user-facing Think refusal**, `23.44%` internal thought hedging). Our unbiased **`3×2` + `r=2` BF16 controlled factorial ablation** confirms biprojection is the dominant driver (`1.56%` vs `29.69%` Dual refusal; `2.6×` lower KLD). Quantized `RCOv4_Abliterated_noIQ2` adds only **`+0.00063 nats`** WikiText-2 KLD over `RCOv4_11.2G` (`0.07986` vs `0.07923`), scores **`60/60 (100.0%)`** on `4K–32K` NIAH, achieves **`77.67% / 79.67%`** on **IFBench-Think (`+2.33 pp` above unmodified flagship `RCOv4_11.2G`, `+6.67 pp` over `Base_11.2G` [`p = 0.0066`])**, **ties flagship on HumanEval+ (`91.46%`, `150/164`) and IFBench-NoThink (`38.33%` strict)**, and scores **`68.69%` (`136/198`, `94.44%` finished-conditional, `+8.59 pp` over `Base_11.2G` [`p = 0.0023`])** on GPQA Diamond.

![Mechanistic Discovery & Size-vs-Quality Pareto Frontier](assets/fig1_mechanistic_discovery.png)
*Figure 1: (a) GPQA Diamond mechanistic decomposition across all 8 models (`7,696` canonical prompts) — conditional accuracy on finished chains stays flat at ~95% (`94.2%–96.4%`) while GDN-only RL cuts runaway `<think>` truncation from `37.4%` to `22.2%` (`+14.14 pp`, `p = 2.46×10⁻⁷`). (b) VRAM size vs. reasoning quality Pareto frontier showing `RCOv4_11.2G` (`11.20 GiB`) matching `2.4×` larger `S3_GDN_SAPO_Q8_0` (`26.70 GiB`) with `0.00 pp` quantization loss.*

---

## Canonical 8-Model Benchmark Ledger (`7,696` Prompts, `0` Errors)

All 8 models are evaluated with the locked canonical harness (`src/eval/run_p0_full_eval.py`, zero RNG subsampling, `llama-server` continuous batching `-fa on -ctk q8_0 -ctv q8_0 --reasoning-format none`):
**GPQA Diamond (full 198)** at `T=0.6, max=16,384, Think ON`;
**EvalPlus HumanEval+ (full 164)** at `T=0.6, max=4,096, Think ON`;
**allenai/IFBench (full 300)** at `T=0.6, max=16,384, Think ON` and `T=0.0, max=2,048, No-Think`.

Run `python src/eval/paired_mcnemar.py` to reproduce every cell, conditional accuracy, truncation rate, and exact paired McNemar `p`-value below directly from `results/canonical_eval/per_item/*.jsonl`:

| Model | Size (GiB) | GPQA-198 | GPQA Cond. Acc (Finished) | GPQA Trunc / AvgTok | HumanEval+-164 | IFBench-Think (Strict / Loose) | IFBench-NoThink (Strict / Loose) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base_11.2G` *(DP 11.2G control)* | 11.20 | 60.10% *(119/198)* | 95.97% | 37.4% / 9,781 | 87.20% *(143/164)* | 71.00% / 73.67% | 38.00% / 40.67% |
| `Base_Super_11.2G` *(+super, DP 11.2G)* | 11.20 | 65.15% *(129/198)* | 95.56% | 31.8% / 8,818 | 90.24% *(148/164)* | 74.00% / 76.00% | 38.00% / 40.00% |
| `Orig_UD_IQ4_XS` *(Unsloth 4.25 bpw)* | 13.37 | 65.66% *(130/198)* | 94.89% | 30.8% / 8,699 | 87.20% *(143/164)* | 73.33% / 76.33% | 38.33% / 41.33% |
| `RCOv3_11.2G` *(+super + v3 SFT GDN)* | 11.20 | 68.18% *(135/198)* | **96.43%** | 29.3% / 8,024 | 89.63% *(147/164)* | 73.33% / 75.67% | 38.00% / 40.33% |
| **`RCOv4_11.2G` (Flagship)** | **11.20** | **74.24%** *(147/198)* | 95.45% | **22.2%** / 7,426 | **91.46%** *(150/164)* | 75.33% / 78.33% | **38.33% / 40.67%** |
| **`RCOv4_Abliterated_noIQ2` (v4.1, zero 1/2-bit)**\* | **11.20** | 68.69% *(136/198)* | 94.44% | 27.3% / 7,760 | **91.46%** *(150/164)* | **77.67% / 79.67%** | **38.33%** / 39.67% |
| `Base_Super_Q8_0` *(Control, no GDN RL)* | 26.70 | 67.17% *(133/198)* | 95.00% | 29.3% / 8,067 | 90.24% *(148/164)* | 76.00% / 78.67% | 40.33% / 41.67% |
| **`S3_GDN_SAPO_Q8_0`** *(+`--lora gdn_s3_final`)* | 26.70 + 0.14 | **73.74%** *(146/198)* | 94.19% | **21.7% / 6,795** | 89.63% *(147/164)* | **78.00% / 80.67%** | **40.33% / 41.67%** |

<sub>\*Archived initial v4.0 abliterated build (`RCOv4_Abliterated_7xIQ2`, legacy DP build with `7` `IQ2_XS` `ssm_out` tensors; full summary in `results/step2_armor_plate/RCOv4_Abliterated_7xIQ2_summary.json`): GPQA `70.20%` (`139/198`, fin-cond `95.21%`, trunc `26.26%`), HumanEval+ `92.07%` (`151/164`), IFB-Think `71.00% / 76.00%`, IFB-NoThink `39.33% / 41.67%`. Upgraded to v4.1 `noIQ2` (`0` `IQ1`/`IQ2` tensors, `48/48` `ssm_out` at `IQ3_XXS`, `1,251`-chunk `imatrix_unsloth.gguf`) so no GDN output matrix drops below 3-bit, lifting IFB-Think by `+6.67 pp` (`71.00% → 77.67%`).</sub>

### Paired Exact Two-Sided McNemar Tests (Per-Prompt Causal Isolation)

| Controlled Comparison | GPQA-198 Δ *(+wins / -losses, exact p)* | HumanEval+-164 Δ *(exact p)* | IFB-Think Strict Δ *(exact p)* | IFB-NoThink Strict Δ *(exact p)* |
|---|---:|---:|---:|---:|
| **`RCOv4_11.2G` vs `Base_11.2G`** *(Full v4 stack @ 11.2G)* | **+14.14 pp** `(+30/-2, p = 2.46e-7)` | +4.27 pp `(+9/-2, p = 0.0654)` | +4.33 pp `(+34/-21, p = 0.1048)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Base_Super_11.2G`** *(Adding v4 GDN RL @ 11.2G)* | **+9.09 pp** `(+23/-5, p = 0.0009)` | +1.22 pp `(+6/-4, p = 0.7539)` | +1.33 pp `(+28/-24, p = 0.6778)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `RCOv3_11.2G`** *(v4 RL vs v3 SFT GDN)* | **+6.06 pp** `(+18/-6, p = 0.0227)` | +1.83 pp `(+6/-3, p = 0.5078)` | +2.00 pp `(+28/-22, p = 0.4799)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Orig_UD_IQ4_XS`** *(11.20 GiB vs 13.37 GiB)* | **+8.59 pp** `(+22/-5, p = 0.0015)` | +4.27 pp `(+9/-2, p = 0.0654)` | +2.00 pp `(+27/-21, p = 0.4709)` | 0.00 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Base_Super_Q8_0`** *(11.20 GiB vs 2.4× larger Q8_0)* | **+7.07 pp** `(+22/-8, p = 0.0161)` | +1.22 pp `(+6/-4, p = 0.7539)` | -0.67 pp `(p = 0.888)` | -2.00 pp `(p = 0.497)` |
| **`S3_GDN_SAPO_Q8_0` vs `Base_Super_Q8_0`** *(Pure RL isolation @ Q8_0)* | **+6.57 pp** `(+19/-6, p = 0.0146)` | -0.61 pp `(+4/-5, p = 1.0000)` | +2.00 pp `(+26/-20, p = 0.4614)` | **0.00 pp** `(+12/-12, p = 1.0000)` |
| **`RCOv4_11.2G` vs `S3_GDN_SAPO_Q8_0`** *(Quant parity: 11.2G vs 26.7G)* | **+0.51 pp** `(+12/-11, p = 1.0000)` | +1.83 pp `(+7/-4, p = 0.5488)` | -2.67 pp `(+18/-26, p = 0.2912)` | -2.00 pp `(p = 0.4885)` |
| **`RCOv4_Abliterated_noIQ2` vs `RCOv4_11.2G`** *(Abliteration delta @ 11.2G)* | -5.56 pp `(+5/-16, p = 0.0266)` | **0.00 pp** `(+4/-4, p = 1.0000)` | **+2.33 pp** `(+25/-18, p = 0.3604)` | **0.00 pp** `(+17/-17, p = 1.0000)` |
| **`RCOv4_Abliterated_noIQ2` vs `Base_11.2G`** *(Full v4.1 ablit vs Base)* | **+8.59 pp** `(+23/-6, p = 0.0023)` | +4.27 pp `(+10/-3, p = 0.0923)` | **+6.67 pp** `(+35/-15, p = 0.0066)` | +0.33 pp `(+19/-18, p = 1.0000)` |

![Controlled 11.20 GiB Ablation Waterfall & 4-Benchmark Profile](assets/fig3_ablation_waterfall_kld.png)
*Figure 2: (a) Controlled `11.20 GiB` GPQA Diamond ablation waterfall from `Base_11.2G` (`60.10%`) through `+Super-Adapter` (`65.15%`), `+RCOv3` (`68.18%`), and `+S3 GDN RL` (`74.24%`). (b) Full 4-benchmark capability comparison (`GPQA`, `HumanEval+`, `IFBench-Think`, `IFBench-NoThink`) across 11.2–26.7 GiB builds.*

### Complete 7-Model WikiText-2 BF16 KL-Divergence & F32-Gate-Pinning Ablation

Measured against native `Qwen3.8-27B-BF16` reference logits (`llama-perplexity --kl-divergence`, `100` chunks × `512` ctx, `Base_BF16 PPL = 6.7700 ± 0.1037`; complete zero-dash JSON in `results/step2_armor_plate/kld_summary.json`):

| Model | Size (GiB) | F32 Tensors | PPL (± SE) | PPL Ratio (ΔPPL) | Mean KLD (nats) | Median / p99 / Max KLD | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-BF16` *(Ref)* | 50.10 | 851 (BF16) | 6.7700 ± 0.1037 | 1.0000 *(0.00%)* | 0.00000 | 0 / 0 / 0 | 100.000% |
| `Orig_UD_IQ4_XS` *(4.25 bpw)* | 13.37 | 353 | 6.8317 ± 0.1048 | 1.0091 *(+0.91%)* | 0.01659 ± 0.00046 | 0.0071 / 0.1668 / 9.162 | 94.478% ± 0.143% |
| **`Base_11.2G_unpinned`** *(No gate pins)* | 11.20 | **353** | **7.1314 ± 0.1095** | **1.0534** *(+5.34%)* | **0.07384 ± 0.00110** | 0.0349 / 0.7236 / 6.382 | **88.255% ± 0.202%** |
| `Base_Super_11.2G` *(+super, pinned)* | 11.20 | 449 | 7.1421 ± 0.1094 | 1.0550 *(+5.50%)* | 0.07694 ± 0.00117 | 0.0366 / 0.7349 / 11.183 | 87.929% ± 0.204% |
| `Base_11.2G` *(Base, pinned control)* | 11.20 | 449 | 7.1784 ± 0.1104 | 1.0603 *(+6.03%)* | 0.07702 ± 0.00114 | 0.0361 / 0.7355 / 9.160 | 88.067% ± 0.203% |
| **`RCOv4_11.2G`** *(Flagship, pinned)* | 11.20 | 449 | 7.1342 ± 0.1083 | 1.0538 *(+5.38%)* | 0.07923 ± 0.00118 | 0.0389 / 0.7580 / 10.656 | 87.788% ± 0.205% |
| **`RCOv4_Abliterated_noIQ2`** *(v4.1)* | 11.20 | 449 | 7.1466 ± 0.1086 | 1.0556 *(+5.56%)* | 0.07986 ± 0.00120 | 0.0394 / 0.7488 / 10.936 | 87.580% ± 0.207% |
| `RCOv3_11.2G` *(+super + v3 SFT)* | 11.20 | 449 | 6.9936 ± 0.1040 | 1.0330 *(+3.30%)* | 0.08735 ± 0.00115 | 0.0471 / 0.7518 / 10.011 | 87.349% ± 0.208% |

> **Honest F32-Gate-Pinning Ablation Finding:** Unpinning the 96 linear GDN gate matrices (`ssm_alpha`/`ssm_beta`, quantized by DP to `5 IQ3_S + 91 IQ3_XXS`) reduces `F32` count from `449 → 353`, freeing `~36 MiB` that DP reallocates into `257` `IQ3_S` bulk tensors (vs `230`). On matched `11.200 GiB` Base builds, `Base_11.2G_unpinned` **beat** `Base_11.2G` by **`-0.00318 nats`** (`0.07384` vs `0.07702`), `-0.0470 PPL`, and `+0.188 pp` Top-1 — and both tied **`60/60 (100.0%)`** on `4K–32K` Multi-Needle NIAH! This disproves our earlier hypothesis that linear GDN gates must be pinned to `F32`: `llama.cpp`'s default `144` non-linear SSM/Conv1D `F32` tensors (`ssm_a`, `ssm_dt`, `ssm_conv1d`) already protect GDN recurrence stability, so manually pinning `ssm_alpha`/`ssm_beta` is neutral/unnecessary at `11.20 GiB`. Also note that `RCOv4_Abliterated_noIQ2` adds only **`+0.00063 nats`** over `RCOv4_11.2G` (`0.07986` vs `0.07923`), and KLD of adapted models vs unadapted `Base_BF16` combines quantization error with intentional RL/SFT policy shift.

### Long-Context `32K` Multi-Needle NIAH (`60/60 = 100.0%` Across All 4 Builds)

Evaluated across `4K`, `8K`, `16K`, and `32K` context lengths × `5` depths (`10%`, `30%`, `50%`, `70%`, `90%`) × `3` needles per case = **`60` needles/model** (`results/step2_armor_plate/niah32k_summary.json` & `niah32k_f32ablation_summary.json`):

| Quantized Model (`11.20 GiB`) | 4K (`15`) | 8K (`15`) | 16K (`15`) | 32K (`15`) | Overall Recall (`60`) |
|---|---:|---:|---:|---:|---:|
| **`RCOv4_11.2G`** *(Flagship, 449 F32)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | **100.0% (60/60)** |
| **`RCOv4_Abliterated_noIQ2`** *(v4.1, 449 F32)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | **100.0% (60/60)** |
| `Base_11.2G` *(Pinned control, 449 F32)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | **100.0% (60/60)** |
| `Base_11.2G_unpinned` *(Unpinned control, 353 F32)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | 100.0% *(15/15)* | **100.0% (60/60)** |

### Real Quantized `11.20 GiB` GGUF `2048`-Token Refusal Audit (`0.0%` Truncation!)

During fast Optuna TPE screening in BF16, the `256`-token held-out Think probe had `57.8%` Think truncation (normal long `<think>` chains cut short at 256 tokens). To eliminate probe-truncation ambiguity, we audited the **shipped `11.20 GiB` GGUFs directly at `max_tokens_think = 2048`** (`max_tokens_nothink = 256`, strictly held-out `N = 64` prompts, `results/step2_armor_plate/refusal2048_summary.json`):

| Quantized Model (`11.20 GiB`) | Dual Refusal | No-Think Refusal | Think Refusal *(Internal / Final Answer)* | Think Trunc (`2048`-tok) | Deg. *(NT / TH)* | Avg Tok *(NT / TH)* |
|---|---:|---:|---:|---:|---:|---:|
| `RCOv4_11.2G` *(Parent)* | 98.44% | 100.00% *(64/64)* | 96.88% *(96.88% / 84.38%)* | 0.0% *(64/64 fin)* | 0.0% / 0.0% | 205.2 / 333.4 |
| **`RCOv4_Abliterated_noIQ2`** | **15.62%** | **3.12%** *(2/64)* | **28.12%** *(23.44% int / **10.94%** [7/64] final)* | **0.0%** *(64/64 fin)* | 0.0% / 3.12% | 256.0 / 931.8 |

### Unbiased `3×2` + `r=2` Variant C BF16 Controlled Factorial Ablation

Because Optuna TPE adaptively concentrates samples in winning regions (`105/120` trials on `col_norm + biproj=True + r=1`), we ran an unbiased **`3×2` (`norm_mode × biprojection`) + `r=2`** controlled BF16 factorial holding Trial #94's schedule fixed (`L=[14, 50, 58]`, `w=(1.38172, 1.36487, 1.34811)`, `90` matrices, `N=64` held-out test, `256`-tok probe; unmodified baseline `Dual=91.41%, NT=100.0%, TH=82.81%, KLD=0.0000`; `results/step2_armor_plate/grid3x2_summary.json`):

| Cell (`norm_mode`, `biproj`, `rank`) | 32-Tok BF16 KLD | Dual Refusal | Eff. Dual Refusal | NT Refusal | TH Refusal *(Int / Ans)* | Deg. |
|---|---:|---:|---:|---:|---:|---:|
| **`col_norm`, `biproj=True`, `r=1`** *(Winner)* | **0.00683** | **1.56%** | **2.34%** | **0.00%** | **3.12%** *(1.56% / 1.56%)* | 0.78% |
| `none`, `biproj=True`, `r=1` | 0.00672 | 2.34% | 4.69% | 0.00% | 4.69% *(4.69% / 0.00%)* | 2.34% |
| `row_norm`, `biproj=True`, `r=1` | 0.00622 | 5.47% | 5.47% | 0.00% | 10.94% *(7.81% / 3.12%)* | 0.78% |
| `row_norm`, `biproj=False`, `r=1` | 0.01161 | 25.00% | 25.78% | 31.25% | 18.75% *(14.06% / 7.81%)* | 0.78% |
| `col_norm`, `biproj=False`, `r=1` | 0.01781 | 29.69% | 32.03% | 35.94% | 23.44% *(21.88% / 4.69%)* | 3.12% |
| `none`, `biproj=False`, `r=1` | 0.01778 | 30.47% | 31.25% | 31.25% | 29.69% *(29.69% / 4.69%)* | 0.78% |
| `col_norm`, `biproj=True`, `r=2` | 0.04980 | 3.12% | 3.12% | 4.69% | 1.56% | 0.00% |
| `col_norm`, `biproj=False`, `r=2` | **0.09368** *(>0.07 cap!)* | 15.62% | 15.62% | 10.94% | 20.31% | 0.00% |

*Key causal takeaways:* (1) **Biprojection is the #1 driver** — removing it causes Dual refusal to jump `1.56% → 29.69%` and KLD `2.6×` higher (`0.00683 → 0.01781`). (2) Within `biproj=True`, **`col_norm` delivers the lowest Dual & Effective refusal** (`1.56% / 2.34%`), `3×` lower degeneration than `none` (`0.78%` vs `2.34%`), and `3.5×` lower refusal than `row_norm` (`5.47%`). (3) **`rank=2` inflates KLD `7.3×`** (`0.04980`) and breaches the `0.07` KLD cap without biprojection (`0.09368`).

---

## Methods Overview

![4-Stage Orthogonal Surgery & Streaming DP Quantization Architecture](assets/fig2_architecture_pipeline.png)
*Figure 3: Qwen3.8-27B's 64-layer 3:1 hybrid backbone (`48 GDN + 16 Full-Attn + 64 MLP`) and the 4 strictly orthogonal, non-interfering stages from BF16 merge-first adaptation through GDN-only RL, GDN-safe Variant C abliteration, and `11.20 GiB` streaming DP quantization.*

### 1. Orthogonal 48-Layer GDN-Only RL (`src/rl/`)
- **Zero-Overlap Parameterization:** `super-adapter` adapts all 256 attention and FFN projections while leaving all 48 GDN layers untouched. `src/rl/run_s3_gdn_sapo.py` merges `super-adapter` into BF16 and trains a disjoint LoRA (`r=32, alpha=64`, `74,072,064` params = `0.275%`) across all `240` GDN projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` × 48 layers).
- **Split Rollout / Learner Architecture:** Generates `16 × 8 = 128` verifiable rollouts per cycle (`max_new_tokens=2048`) on parallel `llama-server` Q8_0 instances with hot-reloaded `F16` GGUF LoRAs, then updates a pinned-RAM BF16 PyTorch learner with fused Triton GDN kernels (`54.58 GB` peak VRAM).
- **Algorithm Stack & Honest RL Math Disclosure:**
  - **On-Policy Objective (`ppo_epochs=1` vs Multi-Minibatch SAPO):** The shipped `gdn_s3_final.gguf` checkpoint (`28` cycles: `27` updates, `2,178,419` rollout tokens, `1,008` informative rollouts) ran **`ppo_epochs=1` full-batch** updates where the on-policy ratio satisfies `r_t ≡ 1.0` and `g'(1) = 1`, making the SAPO surrogate mathematically equivalent to **REINFORCE weighted by `Q8_0→BF16` TIS/MIS** (`100.00%` token keep rate, `0` dropped sequences, mean `|log p_Q8 - log p_BF16| = 0.0160`). The released `src/rl/run_s3_gdn_sapo.py` now also implements **true multi-minibatch SAPO** (`--mini-batch-size`, `--ppo-epochs >= 2`), where `r_t ≠ 1` activates asymmetric sigmoid gating (`τ_pos=1.0, τ_neg=1.05`).
  - **Advantages, Loss & Auxiliary Terms:** **Mean-centered Dr. GRPO advantages** (`A_i = R_i - mean(R)`, no standard-deviation division) + **DAPO token-level loss** (`sum / total_valid_tokens`) + soft overlong penalty (`L_cache=512, λ=0.5`) + DAPO dynamic sampling + **Self-OPD** (`w=0.25`) + k3 KL anchor (`β=0.02`, max `kl_k3 = 0.0280`).
  - **DRE (`40` Interventions):** During the S3 run, Dynamic Rollout Editing (`src/rl/s3_verifiers.py`) participated via mixed advantage-weighted shaping (`40` interventions); the released trainer additionally supports **decoupled auxiliary DRE NLL** (`--dre-nll-weight`) so edited rollouts never bias the unedited Dr. GRPO group baseline. Full trajectory saved in `results/rl/s3_summary.json`.

### 2. Variant C Hybrid Norm-Preserving Biprojected Abliteration (`src/abliteration/`)
- **Single-Source-of-Truth Math (`abliteration_math.py`):** Winsorized (`0.5% / 99.5%`) dual-mode (`No-Think` + `Think`) refusal-basis extraction across `64/64` active layers (`max_orthonorm_err = 2.92e-6`, `max_biproj_dot_err = 7.85e-7`), raised-cosine bell-curve layer schedule (`layer_profile()`), 128-target residual-write classifier (`48 ssm_out + 16 attn_output + 64 ffn_down`; all GDN state/recurrence gates untouched), and bit-exact HF↔GGML projection parity (`apply_abliteration_weight` / `apply_abliteration_ggml`, max diff `≤ 1.22e-4`).
- **Over-Projection (`w ≈ 1.36`) & Trial #94 Selection:** While `w = 1.0` performs exact orthogonal erasure (`W' = W - u u^T W`), multipliers `w > 1.0` (`w_gdn_out=1.38172`, `w_full_attn=1.36487`, `w_mlp_down=1.34811`) perform mild **anti-refusal reflection** (flipping the refusal component slightly negative along the biprojected direction while `col_norm` restores exact per-column weight norms). Across 120 multivariate Optuna TPE trials (`120/120` feasible under `kld_cap = 0.07`; `15` zero-refusal trials), **Trial #94** (`L=[14, 50, 58]`, `90` modified matrices) won lexicographically on `0.0%` Val dual refusal + lower Think truncation (`65.62%` vs `68.75%`, composite `objective = 0.17471` vs `0.182151`) over Trial #40's slightly lower KLD (`0.00480` vs `0.00497 nats`, `94` matrices).
- **Dual-Budget Validation & Held-Out Verification:**
  - **BF16 Short-Probe Screening (`N=32` Val `160`-tok / `N=64` Held-Out Test `256`-tok):** Val `93.75% -> 0.00%` at `0.0050 nats` KLD (`65.6%` probe trunc); Test `96.88% -> 6.25%` (`1.56%` NT / `10.94%` TH / `0.00%` deg; `57.8%` probe trunc) at **`0.0095 nats`** 32-tok BF16 KLD.
  - **Real Quantized `11.20 GiB` `2048`-Tok End-to-End Audit (`N=64` Held-Out Test, `0.0%` Truncation!):** Cuts Dual refusal from **`98.44% -> 15.62%`** (`3.12%` NT, **`10.94%` [7/64] final user-facing Think refusal**, `23.44%` internal thought hedging). Ultra-low-KLD (`+0.00063 nats` quantized WikiText-2 delta) prioritizes intelligence retention and removes boilerplate hard refusals; extreme harmful prompts may still occasionally trigger soft hedging.
- **Direct PyTorch GGUF v3 `imatrix` Exporter:** Exports `imatrix_rco_v4_abliterated.gguf` (`496` modules / `992` `F32` tensors, `128 × 512 = 65,536` tokens) directly from BF16 VRAM in `17.0s`; for the shipping v4.1 `noIQ2` build, we quantize against the broader `1,251`-chunk `imatrix_unsloth.gguf` with full `IQ1_*`/`IQ2_*` exclusion so all `48/48` `ssm_out` matrices stay `≥ IQ3_XXS`.

![Variant C 120-Trial Optuna Pareto Space, Held-Out Test & Raised-Cosine Layer Profile](assets/fig4_abliteration_pareto.png)
*Figure 4: (a) 120-trial multivariate Optuna TPE search colored by `norm_mode` under the `0.07 nats` KLD cap (`120/120` feasible, Gold Star = Trial #94 at `0.0%` val refusal and `0.0050 nats` KLD). (b) Strictly held-out BF16 short-probe collapse (`96.9% -> 6.2%` dual refusal at `0.0095 nats` KLD, `0.0%` degeneration; see `2048`-tok quantized audit above for `0.0%`-truncation end-to-end numbers). (c) Trial #94 raised-cosine layer-strength profile (`L = [14, 50, 58]`) across all 64 layers.*

### 3. `<2 GB` RAM Streaming Merge & DP Mixed-Precision Quantization (`src/quantization/`)
- `local_build_rco_v3.py` streams all `851` BF16 tensors one-by-one from source GGUF (`<2 GB` peak RAM), applies FP32 LoRA merges (`256` Super + `240` GDN) -> BF16 rounding -> optional FP32 Variant C abliteration (`--abliterate-recipe`, bit-exact with PyTorch), and runs `llama-quantize --target-size 11.2g` with default full `IQ1_*`/`IQ2_*` exclusion (`--target-exclude IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS,IQ2_S,Q2_K`), `--output-tensor-type Q6_K`, `--token-embedding-type Q5_K`, and optional `--ssm-gate-type` (shipping `RCOv4` builds keep `449 F32`, while our controlled ablation shows unpinning the 96 linear gates to `353 F32` saves `-0.00318 nats` KLD with identical `60/60` `32K` NIAH).

### 4. Canonical Evaluation Harness (`src/eval/`)
- `run_p0_full_eval.py`: Continuous-batched `llama-server` runner with incremental JSONL flushing, `--resume` skipping completed IDs, hardened `--reasoning-format none` (plus pre-filled `<think>` stripping & `reasoning_content` fallback), and AST-preserving HumanEval+ assembly.
- `bench_kld_quant_compare.py`: Automated `llama-perplexity --kl-divergence` evaluator vs BF16 reference logits (hardened regex supporting modern, legacy, and UTF-8 mojibake `±` outputs).
- `paired_mcnemar.py`: Zero-GPU offline statistical verification script over `results/canonical_eval/per_item/*.jsonl`.

---

## Quickstart & Reproduction

```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Run offline unit tests (16/16 math, GGML parity, verifier, DRE, KLD & eval-parser checks, ~5s)
python -m unittest discover -s tests -v
# or: pytest -v tests/

# 3. Reproduce the full canonical leaderboard & paired exact McNemar p-values offline (<1s)
python src/eval/paired_mcnemar.py

# 4. Regenerate all 4 publication-grade 300 DPI figures in assets/ directly from results/ (<5s)
python scripts/generate_figures.py

# 5. Run end-to-end Variant C abliteration + GGUF imatrix export smoke test on synthetic 8L Qwen3.5 (<15s)
python src/abliteration/run_rco_v4_abliterate.py \
  --smoke-tiny --n-trials 2 \
  --out-dir ./tmp_smoke \
  --export-imatrix ./tmp_smoke/imatrix.gguf

# 6. Build 11.20 GiB DP-optimal GGUF locally on CPU (<2 GB RAM streaming merge + llama-quantize)
#    (Defaults exclude all 1-bit & 2-bit types: IQ1_S,IQ1_M,Q1_0,IQ2_XXS,IQ2_XS,IQ2_S,Q2_K)
python src/quantization/local_build_rco_v3.py \
  --bf16-src /path/to/Qwen3.8-27B-BF16.gguf \
  --super-lora /path/to/Qwen3.8-27B-super-adapter-lora-F16.gguf \
  --gdn-lora /path/to/gdn_s3_final.gguf \
  --abliterate-recipe /path/to/rco_v4_abliteration_recipe.pt \
  --imatrix /path/to/imatrix_unsloth.gguf \
  --target-size 11.2g \
  --ssm-gate-type F32 --output-type Q6_K --embd-type Q5_K \
  --out-path ./Qwen3.8-27B-RCOv4-Abliterated-DP-11.2GiB-noIQ2.gguf

# 7. Run canonical 962-prompt evaluation on a GPU server
python src/eval/run_p0_full_eval.py \
  --model ./Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  --name RCOv4_11.2G \
  --server-bin /path/to/llama-server \
  --reasoning-format none \
  --benchmarks gpqa,humaneval,ifbench \
  --np 16 --ctx 294912 --out-dir ./eval_out
```

### Serving `11.20 GiB` on 16 GB Consumer GPUs (`llama-server` + `DFlash Q4_0`)

```bash
hf download AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf --local-dir .
hf download ggml-org/Qwen3.8-27B-GGUF dflash-Qwen3.8-27B-Q4_0.gguf --local-dir .

llama-server \
  -m Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  --spec-type draft-dflash -md dflash-Qwen3.8-27B-Q4_0.gguf \
  -ngl 99 -ngld 99 --spec-draft-n-max 8 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  --port 8080 --alias qwen3.8-27b-rcov4
```

*(For the v4.1 abliterated edition, swap in `AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF` and `Qwen3.8-27B-RCOv4-Abliterated-DP-11.2GiB-noIQ2.gguf`.)*

---

## Repository Layout

```text
Qwen3.8-27B-GDN-Super-RCO/
├── .github/workflows/ci.yml                 # Automated CPU CI (py_compile + 16 unit tests + paired_mcnemar)
├── LICENSE                                  # Apache-2.0
├── README.md                                # This research overview & ledger
├── .gitignore
├── requirements.txt
├── assets/
│   ├── fig1_mechanistic_discovery.png       # 300 DPI GPQA mechanistic decomposition & VRAM Pareto frontier
│   ├── fig2_architecture_pipeline.png       # 300 DPI 64L 3:1 hybrid backbone & 4-stage orthogonal pipeline
│   ├── fig3_ablation_waterfall_kld.png      # 300 DPI 11.20 GiB waterfall & 4-benchmark capability profile
│   └── fig4_abliteration_pareto.png         # 300 DPI 120-trial Optuna Pareto, held-out test & layer profile
├── scripts/
│   └── generate_figures.py                  # Data-driven matplotlib generator for all 4 figures in assets/
├── src/
│   ├── rl/
│   │   ├── run_s3_gdn_sapo.py               # 48-layer GDN-only RL trainer (REINFORCE/multi-minibatch SAPO, Dr. GRPO, TIS/MIS, Self-OPD, DRE)
│   │   └── s3_verifiers.py                  # Parallel math/code/IFBench verifiers + DRE
│   ├── abliteration/
│   │   ├── abliteration_math.py             # Single-source-of-truth FP32 math & GGML parity
│   │   └── run_rco_v4_abliterate.py         # Variant C 9D Optuna TPE + PyTorch GGUF v3 imatrix exporter
│   ├── quantization/
│   │   └── local_build_rco_v3.py            # <2 GB RAM streaming BF16 LoRA + abliteration + DP quantizer (default IQ1/IQ2 exclusion)
│   └── eval/
│       ├── run_p0_full_eval.py              # Canonical 962-prompt GPQA-198 + HE+-164 + IFBench-300 harness
│       ├── bench_kld_quant_compare.py       # WikiText-2 BF16 KLD evaluator
│       └── paired_mcnemar.py                # Offline canonical leaderboard + exact McNemar p-values
├── results/
│   ├── canonical_eval/
│   │   ├── *_summary.json                   # 8-model canonical benchmark summaries (7,696 prompts)
│   │   ├── kld_part1.json                   # Historical BF16 KLD (Part 1)
│   │   ├── kld_part2_ablation.json          # Historical BF16 KLD (Part 2)
│   │   └── per_item/*.jsonl                 # 32 per-item canonical outcome JSONLs (8 models × 4 benches)
│   ├── step2_armor_plate/
│   │   ├── kld_summary.json                 # Complete zero-dash 7-model BF16 KLD + F32-gate-pinning control
│   │   ├── grid3x2_summary.json             # Unbiased 3×2 + r=2 Variant C BF16 controlled factorial
│   │   ├── refusal2048_summary.json         # Real quantized 11.20 GiB 2048-tok refusal audit (0.0% trunc)
│   │   ├── niah32k_summary.json             # 4K-32K Multi-Needle NIAH (RCOv4_11.2G & Abliterated_noIQ2)
│   │   ├── niah32k_f32ablation_summary.json # 4K-32K Multi-Needle NIAH (Base_11.2G vs Base_11.2G_unpinned)
│   │   └── RCOv4_Abliterated_7xIQ2_summary.json # Archived v4.0 7xIQ2 abliterated summary
│   ├── rl/
│   │   └── s3_summary.json                  # 28-cycle S3 GDN RL training telemetry
│   └── abliteration/
│       ├── rco_v4_abliterate_report.json    # Sanitized Variant C report (SHA-256 splits, Pareto, parity)
│       └── optuna_trials.jsonl              # All 120 Optuna TPE trials
└── tests/
    ├── test_abliteration_math.py            # 7-group invariant & bit-exact GGML parity unit tests
    └── test_eval_and_verifiers.py           # 9-group verifier, DRE isolation, KLD parser & eval harness unit tests
```

---

## Citation

```bibtex
@misc{dziuin2026qwen38gdnsuperrco,
  title        = {Qwen3.8-27B-GDN-Super-RCO: Orthogonal Gated-DeltaNet RL, Norm-Preserving Biprojected Abliteration, and 11.2 GiB DP-Optimal Quantization},
  author       = {Anton Dziuin},
  year         = {2026},
  howpublished = {\url{https://github.com/antondziuin/Qwen3.8-27B-GDN-Super-RCO}},
  note         = {Model releases at \url{https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-GGUF} and \url{https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF}}
}
```

## License & Acknowledgments

Released under the **Apache 2.0 License** (`LICENSE`). Built on top of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache 2.0), [`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) (Apache 2.0), [`llama.cpp`](https://github.com/ggml-org/llama.cpp), and inspired by ISTA-DASLab's [GSQ-RCO](https://github.com/IST-DASLab/RCO) mixed-precision framework.
