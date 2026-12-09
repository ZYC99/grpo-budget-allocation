# GRPO Rollout Budget Allocation: Decoupling Variance Reduction vs. Implicit Reweighting

**GRPO 采样预算分配的收益解耦分析** — Systematic causal decoupling of rollout budget allocation in GRPO/RLVR on mathematical reasoning (`Qwen2.5-Math-1.5B`, built on `verl 0.9.1`).

---

## Key Findings

All experiments fix per-step rollout budget (`128 prompts × 8 responses = 1,024 trajectories`, 1 gradient update per step) and evaluate checkpoints under frozen vLLM decoding (`avg@32` on **Clean Val 458** excluding 42 train-val duplicates, and `avg@16` on held-out **MATH500 / AMC23 / AIME24 / AIME25**, reported under both strict `math_dapo` and symbolic-equivalence fixed `R1` scoring across 3 seeds).

### 1. Mechanism Decoupling of Fisher Allocation (`G11`, Stage 5 P1, `lr = 1e-6`, 200 steps, 3 seeds)
Dynamic rollout allocation simultaneously changes **gradient-estimation variance** (more samples on high-information prompts) and **implicit prompt weighting** (token-mean loss gives more weight to prompts with more trajectories). Using our 2×2 decoupling design:

| Group | Allocation Rule | Weight Control | Clean Val 458 (`strict avg@32`) | Δ vs `G0` | MATH500 (`strict avg@16`) | Δ vs `G0` |
|---|---|---|---:|---:|---:|---:|
| **`G0`** | Uniform (`n=8`) | `implicit` | `32.18%` | — | `51.60%` | — |
| **`G11`** | Fisher (`n∈[4,16]`) | `implicit` | **`32.58%`** | **`+0.40 ± 0.18`** | **`52.58%`** | **`+0.98`** |
| **`G12`** | Fisher (`n∈[4,16]`) | `corrected` (de-weighted) | **`32.50%`** | **`+0.32 ± 0.18`** | **`52.40%`** | **`+0.80`** |
| **`G13`** | Uniform (`n=8`) | `reweight` (Fisher weights) | `31.76%` | `−0.42 ± 0.17` | `51.33%` | `−0.27` |

- **80%–82% of `G11`'s gain comes from variance reduction (`G12`)**, while reweighting alone (`G13`) degrades performance across all 3 seeds (`G12 − G13 = +0.73 ± 0.18` on Clean Val 458, 95% seed $t$-CI `[+0.20, +1.27]`; `+1.07 ± 0.28` on MATH500).

### 2. Cross-Estimator (Dr.GRPO / H3) & Cross-Hardware Replication (Stage 6B, Hygon BW1101 DCU, 200 steps, 3 seeds)
Removing GRPO's per-prompt std normalization (`algorithm.norm_adv_by_std_in_grpo=False`) eliminates inverse-$\sigma_p$ scaling and strengthens `G11`'s advantage on an independent ROCm/Hygon DCU hardware stack (all 6 runs paired on the same machine):

| Benchmark & Metric | `G0dr` (3-seed mean) | `G11dr` (3-seed mean) | Paired Δ (`± bootstrap SE`) | 95% Seed $t$-CI ($p$-val) |
|---|---:|---:|---:|---|
| **Clean Val 458** (`strict avg@32`) | `32.36%` | **`32.88%`** | **`+0.53 ± 0.18`** | **`[+0.09, +0.96]`** ($p=0.035$) |
| **All Val 500** (`strict avg@32`) | `33.05%` | **`33.55%`** | **`+0.49 ± 0.17`** | **`[+0.09, +0.90]`** ($p=0.035$) |
| **Held-out All 600** (`strict avg@16`) | `46.66%` | **`47.61%`** | **`+0.95 ± 0.22`** | **`[+0.60, +1.30]`** ($p=0.007$) |
| **Held-out All 600** (`fixed avg@16`) | `55.42%` | **`56.40%`** | **`+0.98 ± 0.23`** | **`[+0.47, +1.48]`** ($p=0.014$) |
| ├─ **MATH500** (`strict` / `fixed`) | `51.77%` / `62.26%` | **`52.78%` / `63.30%`** | **`+1.01` / `+1.04`** | $p=0.038$ / $p=0.048$ |
| **Generated Tokens** | `180.23M` | **`168.89M`** | **−6.3% tokens** | All 3 seeds lower |

### 3. Causal Rescue of 400-Step High-LR Collapse via TIM (`k3tis`, Stage 5 P2) & Equal-Budget Ablation (P3)
- **TIM Rescue (`G0lr5cos400tis`)**: Enabling decoupled token-level TIS (`threshold=2.0`) + `seq_mean_k3` RS (`threshold=0.01`) masks only `0.006%–0.040%` of sequences, keeps `rollout_corr/kl ≤ 0.00064`, rescues collapsed seed 1 (`7.95% → 39.64%`), and lifts 3-seed Clean Val 458 from `28.75%` to **`39.41%`** (beating `G0b256` `+1.10` and `G1` `+1.13` with fewer tokens: `326M` vs `329M`), achieving **MATH500 `61.27%`** (fixed **`72.50%`**) and **AIME25 `10.49%`**.
- **Equal-Budget Larger Batch (`B=256, G=4`, Stage 5 P3)**: Drops to `36.66%` Clean Val 458 (`−0.34` vs `G0`, `−1.18` vs `G11`) and `58.32%` MATH500 (`−1.23 ± 0.32` vs `G11`, 95% $t$-CI `[−2.06, −0.41]`), confirming that halving group size to double batch size does not substitute for dynamic allocation.

---

## Repository Layout

```text
.
├── PLAN.md                          # Pre-registered research plan & hypotheses (H1–H3, Stages 1–6)
├── code/
│   ├── alloc/                       # Core allocator (posterior, rules, weighting, trainer patch, symcheck)
│   ├── scripts/                     # Training queues (CUDA & Hygon), diag_eval, diag_rescore, reward, prep_data, patch_verl
│   ├── tests/                       # 28 unit tests verifying allocation budgets, homogeneity of weighting, & trainer paths
│   ├── tools/make_trainer.py        # Patch generator against verl 0.9.1 RayPPOTrainer.fit
│   ├── run_exp.sh                   # Unified training launcher (auto-detects NVIDIA CUDA vs. Hygon ROCm/DCU)
│   └── README.md                    # Detailed code provenance & setup notes
├── data/                            # Preprocessed train/val/test parquet splits & val_twins.json (42 duplicate indices)
├── report/
│   ├── neurips_2026.{tex,bib,sty,pdf} # Report source, bibliography, and compiled PDF
│   ├── figures/                     # Publication-grade vector PDFs, 300-DPI PNGs, and plotting scripts
│   └── research/                    # Stage-by-stage analysis, JSON summaries (incl. stage6b_h3_results_20261203.json), eval scripts
└── results/
    ├── pro5k_blackwell/             # Stages 1–5 (NVIDIA Blackwell): env freeze, per-problem parquet scores, CSVs, train logs
    └── tc_hygon_dcu/                # Stage 6B Dr.GRPO/H3 (Hygon BW1101 DCU): per-problem parquet scores, CSVs, train logs
```

> **Note on excluded large binaries**: Model checkpoints and raw multi-GB `.gen.pkl` response dumps (~5.4 GB total) are omitted to keep the repository lightweight; every training command, seed, per-problem score parquet, and training log is included for full auditability and reproduction.

---

## Quick Start & Reproduction

### 1. Environment & Unit Tests
```bash
# Built on verl==0.9.1 (Apache-2.0) + tensordict==0.10.0
# NVIDIA Blackwell: torch 2.11.0+cu130, vllm 0.24.0, flash-attn 2.8.3
# Hygon BW1101 DCU: torch 2.10.0+hip6.3, vllm 0.21.0 (run_exp.sh auto-disables CuMem sleep mode)
python -m pytest code/tests -q
```

### 2. Run Experiments
```bash
# Patch verl ZMQ weight-sync socket tag for multi-run concurrency on one host
python code/scripts/patch_verl.py

# Stage 5 P1: G11 mechanism decoupling (G0, G11, G12, G13)
GROUP=G11 SEED=0 GPUS=0,1 STEPS=200 bash code/run_exp.sh
GROUP=G12 SEED=0 GPUS=0,1 STEPS=200 bash code/run_exp.sh
GROUP=G13 SEED=0 GPUS=0,1 STEPS=200 bash code/run_exp.sh

# Stage 5 P2: 400-step high-LR with TIM rescue (k3tis)
GROUP=G0 SEED=0 GPUS=0,1 STEPS=400 LR=5e-6 SCHED=cos TIM=k3tis bash code/run_exp.sh

# Stage 6B (H3): Dr.GRPO estimator-matching control (G0dr vs G11dr)
GROUP=G11 SEED=0 GPUS=0,1 STEPS=200 bash code/run_exp.sh algorithm.norm_adv_by_std_in_grpo=False
```

### 3. Frozen Evaluation, Pure-CPU Rescoring & Plotting
```bash
# Frozen vLLM evaluation (val n=32 or held-out test n=16)
python code/scripts/diag_eval.py --model <merged_dir> --data data/val.parquet --n 32 --out diag/eval/<run>.parquet

# Dual-scorer rescoring (strict math_dapo + fixed R1 symbolic equivalence, pure-CPU)
python code/scripts/diag_rescore.py

# Regenerate publication figures
python report/figures/plot_g11_decoupling.py
python report/figures/plot_tim_400_rescue.py
```

---

## Code Attribution & License

- Original implementation in `code/alloc/`, `code/scripts/`, `code/tests/`, `code/tools/`, `report/figures/`, and `report/research/` is released under the **MIT License** (see [LICENSE](LICENSE)).
- `code/alloc/trainer.py` incorporates `RayPPOTrainer.fit` from [verl 0.9.1](https://github.com/volcengine/verl) under the **Apache-2.0 License**, with two explicitly demarcated patch blocks (`# [ALLOC]` ... `# [/ALLOC]`) generated programmatically by `code/tools/make_trainer.py`.
