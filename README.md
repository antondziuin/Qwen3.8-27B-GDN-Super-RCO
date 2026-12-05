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
| **RCOv4 Abliterated (Variant C)** | **11.200 GiB** (`3.57 bpw`) + fresh `imatrix` + `.pt` recipe | GGUF (`851` tensors, `449 F32`, fresh 496-tensor imatrix) | [`AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF) |
| **Base Model** | 50.11 GiB (BF16) | Safetensors / GGUF | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |
| **Merged Super-Adapter** | 912 MiB (`256` attn/FFN modules) | PEFT / F16 GGUF LoRA | [`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) |

---

## Key Research Findings

1. **Adapting Only `0.275%` of Parameters (48 GDN Layers) Yields `+14.14 pp` on GPQA Diamond (`p = 2.46e-7`):**
   `Qwen/Qwen3.8-27B` (26.90B params) uses a 64-layer `3:1` hybrid layout: **48 Gated DeltaNet (GDN) linear-attention layers** and **16 Full-Attention layers**. Merging `super-adapter` (256 attention/FFN modules) and running **28 cycles of on-policy SAPO RL strictly on the 240 untouched GDN linear projections** (`74.07M` params = `0.275%`, zero overlap -> `496/496` full coverage) lifts **GPQA Diamond (full 198)** from **`60.10%` -> `74.24%`** (`+14.14 pp`, `+30/-2` discordant pairs, paired exact McNemar `p = 2.46e-7`), **HumanEval+ (full 164)** to **`91.46%`** (`150/164`), and **IFBench Think-ON (full 300)** to **`75.33% / 78.33%`** — while requiring **only `4.77h`** of cycle time on a single A100-80GB.
2. **Mechanistic Root Cause — Recurrence-Loop Truncation, Not Missing Knowledge:**
   Across all 7 evaluated models (from `Base_11.2G` to `S3_GDN_SAPO_Q8_0`), **conditional accuracy on non-truncated GPQA chains is flat at `94.19%–96.43%`**. Even at `3.57 bpw`, `Qwen3.8-27B` already possesses the PhD-level scientific knowledge; baseline accuracy collapses because **recurrent state drift / runaway `<think>` loops inside the 48 GDN layers** cause **`37.4%`** of prompts to exhaust the 16K token budget without emitting a final answer. GDN-only SAPO RL + Dynamic Rollout Editing (DRE) slashes GPQA truncation from **`37.4% -> 22.2%`** (`-2,355` average tokens) and halves `Q8_0` IFBench truncation (`10.33% -> 5.00%`) without touching the frozen attention/FFN weights.
3. **Zero Reasoning Loss at `11.20 GiB` vs. `2.4×` Larger `Q8_0`:**
   Pinning all **96 GDN recurrence gates** (`ssm_alpha`/`ssm_beta`) to exact `F32` alongside DP-optimal bit allocation (`llama-quantize --target-size 11.2g`) preserves full reasoning capability: `RCOv4_11.2G` (`11.20 GiB`) matches its `26.70 GiB` `S3_GDN_SAPO_Q8_0` parent on GPQA Diamond (**`74.24%` vs `73.74%`**, `+0.51 pp`, `p = 1.00`) and HumanEval+ (**`91.46%` vs `89.63%`**) while beating un-RL'd `Base_Super_Q8_0` (`26.70 GiB`) by **`+7.07 pp` (`p = 0.0161`)** and fitting comfortably in **16 GB VRAM** (`133–156 tok/s` avg / `175–217 tok/s` code with `DFlash Q4_0` on RTX 5080).
4. **GDN-Safe, Ultra-Low-KLD Abliteration (`Variant C`) + Direct PyTorch GGUF v3 `imatrix` Export:**
   Running 120-trial multivariate Optuna TPE strictly on residual-stream write matrices (`48 ssm_out + 16 attn_output + 64 ffn_down`; all GDN state/recurrence gates untouched) with column-norm-preserving biprojected rank-1 removal (`col_norm`, raised-cosine schedule `L=[14, 50, 58]`, `90` modified tensors) drops boilerplate dual-mode refusal from **`93.75% -> 0.00%`** on validation (**`0.0050 nats`** 32-tok BF16 KLD) and **`96.88% -> 6.25%`** (`1.56%` No-Think / `10.94%` Think / `0.00%` degeneration) on strictly held-out test prompts at only **`0.0095 nats`** BF16 KLD (`7.4×` below the `0.07` cap). A fresh `496`-module / `992`-tensor `F32` `imatrix` is exported directly from PyTorch VRAM in `17.0s` (`0` extra disk) before `<2 GB` RAM streaming quantization.

![Mechanistic Discovery & Size-vs-Quality Pareto Frontier](assets/fig1_mechanistic_discovery.png)
*Figure 1: (a) GPQA Diamond mechanistic decomposition across all 7 models — conditional accuracy on finished chains stays flat at ~95% (`94.2%–96.4%`) while GDN-only SAPO RL cuts runaway `<think>` truncation from `37.4%` to `22.2%` (`+14.14 pp`, `p = 2.46×10⁻⁷`). (b) VRAM size vs. reasoning quality Pareto frontier showing `RCOv4_11.2G` (`11.20 GiB`) matching `2.4×` larger `S3_GDN_SAPO_Q8_0` (`26.70 GiB`) with `0.00 pp` quantization loss.*

---

## Canonical 7-Model Benchmark Ledger (`6,734` Prompts, `0` Errors)

All models are evaluated with the locked canonical harness (`src/eval/run_p0_full_eval.py`, zero RNG subsampling, `llama-server` continuous batching `-fa on -ctk q8_0 -ctv q8_0`):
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
| **`RCOv4_11.2G` (Flagship)** | **11.20** | **74.24%** *(147/198)* | 95.45% | **22.2%** / 7,426 | **91.46%** *(150/164)* | **75.33% / 78.33%** | **38.33% / 40.67%** |
| `Base_Super_Q8_0` *(Control, no GDN RL)* | 26.70 | 67.17% *(133/198)* | 95.00% | 29.3% / 8,067 | 90.24% *(148/164)* | 76.00% / 78.67% | 40.33% / 41.67% |
| **`S3_GDN_SAPO_Q8_0`** *(+`--lora gdn_s3_final`)* | 26.70 + 0.14 | **73.74%** *(146/198)* | 94.19% | **21.7% / 6,795** | 89.63% *(147/164)* | **78.00% / 80.67%** | **40.33% / 41.67%** |
| `RCOv4-Abliterated-11.2G` *(Variant C)* | 11.20 | *In Progress / Pending* | *In Progress* | *In Progress* | *Pending* | *Pending* | *Pending* |

### Paired Exact Two-Sided McNemar Tests (Per-Prompt Causal Isolation)

| Controlled Comparison | GPQA-198 Δ *(+wins / -losses, exact p)* | HumanEval+-164 Δ *(exact p)* | IFB-Think Strict Δ *(exact p)* | IFB-NoThink Strict Δ *(exact p)* |
|---|---:|---:|---:|---:|
| **`RCOv4_11.2G` vs `Base_11.2G`** *(Full v4 stack @ 11.2G)* | **+14.14 pp** `(+30/-2, p = 2.46e-7)` | +4.27 pp `(+9/-2, p = 0.0654)` | +4.33 pp `(+34/-21, p = 0.1048)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Base_Super_11.2G`** *(Adding v4 GDN-SAPO @ 11.2G)* | **+9.09 pp** `(+23/-5, p = 0.0009)` | +1.22 pp `(+6/-4, p = 0.7539)` | +1.33 pp `(+28/-24, p = 0.6778)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `RCOv3_11.2G`** *(v4 SAPO RL vs v3 SFT GDN)* | **+6.06 pp** `(+18/-6, p = 0.0227)` | +1.83 pp `(+6/-3, p = 0.5078)` | +2.00 pp `(+28/-22, p = 0.4799)` | +0.33 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Orig_UD_IQ4_XS`** *(11.20 GiB vs 13.37 GiB)* | **+8.59 pp** `(+22/-5, p = 0.0015)` | +4.27 pp `(+9/-2, p = 0.0654)` | +2.00 pp `(+27/-21, p = 0.4709)` | 0.00 pp `(p = 1.0000)` |
| **`RCOv4_11.2G` vs `Base_Super_Q8_0`** *(11.20 GiB vs 2.4× larger Q8_0)* | **+7.07 pp** `(+22/-8, p = 0.0161)` | +1.22 pp `(+6/-4, p = 0.7539)` | -0.67 pp `(p = 0.888)` | -2.00 pp `(p = 0.497)` |
| **`S3_GDN_SAPO_Q8_0` vs `Base_Super_Q8_0`** *(Pure RL isolation @ Q8_0)* | **+6.57 pp** `(+19/-6, p = 0.0146)` | -0.61 pp `(+4/-5, p = 1.0000)` | +2.00 pp `(+26/-20, p = 0.4614)` | **0.00 pp** `(+12/-12, p = 1.0000)` |
| **`RCOv4_11.2G` vs `S3_GDN_SAPO_Q8_0`** *(Quant parity: 11.2G vs 26.7G)* | **+0.51 pp** `(+12/-11, p = 1.0000)` | +1.83 pp `(+7/-4, p = 0.5488)` | -2.67 pp `(+18/-26, p = 0.2912)` | -2.00 pp `(p = 0.4885)` |

![Controlled 11.20 GiB Ablation Waterfall & 4-Benchmark Profile](assets/fig3_ablation_waterfall_kld.png)
*Figure 2: (a) Controlled `11.20 GiB` GPQA Diamond ablation waterfall from `Base_11.2G` (`60.10%`) through `+Super-Adapter` (`65.15%`), `+RCOv3` (`68.18%`), and `+S3 GDN-SAPO RL` (`74.24%`). (b) Full 4-benchmark capability comparison (`GPQA`, `HumanEval+`, `IFBench-Think`, `IFBench-NoThink`) across 11.2–26.7 GiB builds.*

### WikiText-2 BF16 KL-Divergence Fidelity (`llama-perplexity --kl-divergence`, 100 Chunks × 512 ctx)

Measured against native `Qwen3.8-27B-BF16` reference logits (`ref_bf16.kld`, derived BF16 reference `PPL = 6.7691`; raw JSONs in `results/canonical_eval/kld_part1.json` & `kld_part2_ablation.json`):

| Model | Size (GiB) | PPL (± SE) | PPL Ratio | Mean KLD (nats) | Median / p99 / Max KLD | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-BF16` *(Reference)* | 50.11 | 6.7691 | 1.0000 | 0.00000 | 0 / 0 / 0 | 100.00% |
| **`Base_11.2G`** *(Pure DP 11.2G fidelity)* | 11.20 | 7.1775 ± 0.1104 | 1.0603 ± 0.0030 | **0.07676 ± 0.00110** | 0.0362 / 0.7335 / 5.505 | **88.004% ± 0.203%** |
| **`Base_Super_11.2G`** | 11.20 | 7.1412 ± 0.1094 | 1.0550 ± 0.0029 | **0.07666 ± 0.00113** | 0.0367 / 0.7324 / 9.807 | **87.996% ± 0.204%** |
| `RCOv3_11.2G` *(Part 1 log\*)* | 11.20 | —\* | —\* | —\* | — / — / 8.352 | —\* |
| `Orig_UD_IQ4_XS` *(Part 1 log\*)* | 13.37 | —\* | —\* | —\* | — / — / 8.177 | —\* |

<sub>*`kld_part1.json` ran prior to a stdout regex parser update in `bench_kld_quant_compare.py`, so only `max_kld` was captured for `RCOv3_11.2G` and `Orig_UD_IQ4_XS`; `kld_part2_ablation.json` recorded all metrics cleanly.</sub>

---

## Methods Overview

![4-Stage Orthogonal Surgery & Streaming DP Quantization Architecture](assets/fig2_architecture_pipeline.png)
*Figure 3: Qwen3.8-27B's 64-layer 3:1 hybrid backbone (`48 GDN + 16 Full-Attn + 64 MLP`) and the 4 strictly orthogonal, non-interfering stages from BF16 merge-first adaptation through GDN-only SAPO RL, GDN-safe Variant C abliteration, and `F32`-guarded 11.20 GiB streaming DP quantization.*

### 1. Orthogonal 48-Layer GDN-Only SAPO RL (`src/rl/`)
- **Zero-Overlap Parameterization:** `super-adapter` adapts all 256 attention and FFN projections while leaving all 48 GDN layers untouched. `src/rl/run_s3_gdn_sapo.py` merges `super-adapter` into BF16 and trains a disjoint LoRA (`r=32, alpha=64`, `74,072,064` params = `0.275%`) across all `240` GDN projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` × 48 layers).
- **Split Rollout / Learner Architecture:** Generates `16 × 8 = 128` verifiable rollouts per cycle (`max_new_tokens=2048`) on parallel `llama-server` Q8_0 instances with hot-reloaded `F16` GGUF LoRAs, then updates a pinned-RAM BF16 PyTorch learner with fused Triton GDN kernels (`54.58 GB` peak VRAM).
- **Algorithm Stack:** Asymmetric **SAPO** (`τ_pos=1.0, τ_neg=1.05`) + length-normalized **Dr. GRPO** advantages + soft overlong penalty (`L_cache=512, λ=0.5`) + **DAPO** dynamic sampling (`28` cycles: `27` updates, `2,178,419` rollout tokens, `1,008` informative rollouts) + **TIS/MIS** off-policy Q8_0↔BF16 correction (**`100.00%` token keep rate**, `0` dropped sequences, mean `|log p_Q8 - log p_BF16| = 0.0160`) + **Self-OPD** (`w=0.25`) + **40 DRE** interventions (`src/rl/s3_verifiers.py`) + k3 KL anchor (`β=0.02`, max `kl_k3 = 0.0280`). Full trajectory saved in `results/rl/s3_summary.json`.

### 2. Variant C Hybrid Norm-Preserving Biprojected Abliteration + PyTorch GGUF `imatrix` (`src/abliteration/`)
- **Single-Source-of-Truth Math (`abliteration_math.py`):** Winsorized (`0.5% / 99.5%`) dual-mode (`No-Think` + `Think`) refusal-basis extraction across `64/64` active layers (`max_orthonorm_err = 2.92e-6`, `max_biproj_dot_err = 7.85e-7`), raised-cosine bell-curve layer schedule (`layer_profile()`), 128-target residual-write classifier (`48 ssm_out + 16 attn_output + 64 ffn_down`; all GDN state/recurrence gates untouched), and bit-exact HF↔GGML projection parity (`apply_abliteration_weight` / `apply_abliteration_ggml`, max diff `≤ 1.22e-4`).
- **9D Multivariate Optuna TPE (`run_rco_v4_abliterate.py`):** Strict SHA-256-verified zero-leakage 3-way splits (`128/32/64` harmful from `mlabonne/harmful_behaviors`; `128/32/32` benign from `mlabonne/harmless_alpaca` + 40 curated STEM prompts). Across 120 trials (`120/120` feasible under `kld_cap = 0.07`; `15` zero-refusal / `11` zero-effective-refusal trials), TPE converged onto **`rank=1 + biprojection=True + col_norm`** (`105/120` trials).
- **Trial #94 Winner (`L=[14, 50, 58]`, `w_gdn_out=1.38172`, `w_full_attn=1.36487`, `w_mlp_down=1.34811`, `90` abliterated matrices: `34` GDN + `11` Full-Attn + `45` MLP):**
  - **Validation (`N=32`, 160-tok Think probe):** `93.75% -> 0.00%` dual refusal (`0.00%` NT / `0.00%` TH / `0.00%` deg; `65.6%` Think trunc) at **`0.0050 nats`** 32-tok BF16 KLD.
  - **Strictly Held-Out Test (`N=64`, 256-tok Think probe):** `96.88% -> 6.25%` dual refusal (`1.56%` NT / `10.94%` TH [`9.38%` internal / `1.56%` answer] / `0.00%` deg; `57.8%` Think trunc) at **`0.0095 nats`** 32-tok BF16 KLD.
  - **Behavioral Disclosure:** Ultra-low-KLD (`0.0095 nats`) prioritizes intelligence retention and removes boilerplate hard refusals and benign/borderline false refusals; extreme harmful prompts may still occasionally see soft hedging.
- **Direct PyTorch GGUF v3 `imatrix` Exporter:** Exports `imatrix_rco_v4_abliterated.gguf` (`496` modules / `992` `F32` tensors, `128 × 512 = 65,536` tokens) directly from the abliterated BF16 model in VRAM in `17.0s` (`0` extra disk).

![Variant C 120-Trial Optuna Pareto Space, Held-Out Test & Raised-Cosine Layer Profile](assets/fig4_abliteration_pareto.png)
*Figure 4: (a) 120-trial multivariate Optuna TPE search colored by `norm_mode` under the `0.07 nats` KLD cap (`120/120` feasible, Gold Star = Trial #94 at `0.0%` val refusal and `0.0050 nats` KLD). (b) Strictly held-out test collapse (`96.9% -> 6.2%` dual refusal at `0.0095 nats` KLD, `0.0%` degeneration). (c) Trial #94 raised-cosine layer-strength profile (`L = [14, 50, 58]`) across all 64 layers.*

### 3. `<2 GB` RAM Streaming Merge & DP Mixed-Precision Quantization (`src/quantization/`)
- `local_build_rco_v3.py` streams all `851` BF16 tensors one-by-one from source GGUF (`<2 GB` peak RAM), applies FP32 LoRA merges (`256` Super + `240` GDN) -> BF16 rounding -> optional FP32 Variant C abliteration (`--abliterate-recipe`, bit-exact with PyTorch), and runs `llama-quantize --target-size 11.2g` with `--tensor-type ssm_alpha\.weight=F32 --tensor-type ssm_beta\.weight=F32 --output-tensor-type Q6_K --token-embedding-type Q5_K` plus automatic GGUF header verification (`851` tensors, `449 F32`, `240/240` unfused GDN LoRA compatibility).

### 4. Canonical Evaluation Harness (`src/eval/`)
- `run_p0_full_eval.py`: Continuous-batched `llama-server` runner with incremental JSONL flushing, `--resume` skipping completed IDs, and AST-preserving HumanEval+ assembly (fixing top-level import & helper stripping).
- `bench_kld_quant_compare.py`: Automated `llama-perplexity --kl-divergence` evaluator vs BF16 reference logits.
- `paired_mcnemar.py`: Zero-GPU offline statistical verification script over `results/canonical_eval/per_item/*.jsonl`.

---

## Quickstart & Reproduction

```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Run offline unit tests (7/7 math & bit-exact GGML parity checks, <1s)
python tests/test_abliteration_math.py
# or: pytest -v tests/

# 3. Reproduce the full 7-model canonical leaderboard & paired exact McNemar p-values offline (<1s)
python src/eval/paired_mcnemar.py

# 4. Regenerate all 4 publication-grade 300 DPI figures in assets/ directly from results/ (<5s)
python scripts/generate_figures.py

# 5. Run end-to-end Variant C abliteration + GGUF imatrix export smoke test on synthetic 8L Qwen3.5 (<15s)
python src/abliteration/run_rco_v4_abliterate.py \
  --smoke-tiny --n-trials 2 \
  --out-dir ./tmp_smoke \
  --export-imatrix ./tmp_smoke/imatrix.gguf

# 6. Build 11.20 GiB DP-optimal GGUF locally on CPU (<2 GB RAM streaming merge + llama-quantize)
python src/quantization/local_build_rco_v3.py \
  --bf16-src /path/to/Qwen3.8-27B-BF16.gguf \
  --super-lora /path/to/Qwen3.8-27B-super-adapter-lora-F16.gguf \
  --gdn-lora /path/to/gdn_s3_final.gguf \
  --abliterate-recipe /path/to/rco_v4_abliteration_recipe.pt \
  --imatrix /path/to/imatrix_rco_v4_abliterated.gguf \
  --target-size 11.2g \
  --ssm-gate-type F32 --output-type Q6_K --embd-type Q5_K \
  --out-path ./Qwen3.8-27B-RCOv4-Abliterated-DP-11.2GiB.gguf

# 7. Run canonical 962-prompt evaluation on a GPU server
python src/eval/run_p0_full_eval.py \
  --model ./Qwen3.8-27B-RCOv4-DP-11.2GiB.gguf \
  --name RCOv4_11.2G \
  --server-bin /path/to/llama-server \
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

*(For the abliterated edition, swap in `AntonDziuin/Qwen3.8-27B-GDN-Super-RCO-Abliterated-GGUF` and `Qwen3.8-27B-RCOv4-Abliterated-DP-11.2GiB.gguf`.)*

---

## Repository Layout

```text
Qwen3.8-27B-GDN-Super-RCO/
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
│   │   ├── run_s3_gdn_sapo.py               # 48-layer GDN-only SAPO / Dr. GRPO / TIS-MIS / Self-OPD trainer
│   │   └── s3_verifiers.py                  # Parallel math/code/IFBench verifiers + DRE
│   ├── abliteration/
│   │   ├── abliteration_math.py             # Single-source-of-truth FP32 math & GGML parity
│   │   └── run_rco_v4_abliterate.py         # Variant C 9D Optuna TPE + PyTorch GGUF v3 imatrix exporter
│   ├── quantization/
│   │   └── local_build_rco_v3.py            # <2 GB RAM streaming BF16 LoRA + abliteration + DP quantizer
│   └── eval/
│       ├── run_p0_full_eval.py              # Canonical 962-prompt GPQA-198 + HE+-164 + IFBench-300 harness
│       ├── bench_kld_quant_compare.py       # WikiText-2 BF16 KLD evaluator
│       └── paired_mcnemar.py                # Offline 7-model leaderboard + exact McNemar p-values
├── results/
│   ├── canonical_eval/
│   │   ├── *_summary.json                   # 7-model canonical benchmark summaries
│   │   ├── kld_part1.json                   # BF16 KLD (Part 1)
│   │   ├── kld_part2_ablation.json          # BF16 KLD (Part 2: Base_11.2G & Base_Super_11.2G)
│   │   └── per_item/*.jsonl                 # 28 per-item canonical outcome JSONLs (7 models × 4 benches)
│   ├── rl/
│   │   └── s3_summary.json                  # 28-cycle S3 GDN-SAPO RL training telemetry
│   └── abliteration/
│       ├── rco_v4_abliterate_report.json    # Sanitized Variant C report (SHA-256 splits, Pareto, parity)
│       └── optuna_trials.jsonl              # All 120 Optuna TPE trials
└── tests/
    └── test_abliteration_math.py            # Standalone 7-group invariant & bit-exact GGML parity tests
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
