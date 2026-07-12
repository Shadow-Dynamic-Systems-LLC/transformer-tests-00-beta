# Experiments

> **Historical alpha results withdrawn (2026-07-12).** Experiments 01–04 below
> document the original investigation but their 57–97% and α=0 conclusions
> are invalid. Corrected evidence is recorded in
> `../results/alpha-rerun-20260711.md` and
> `01c_contracted_alpha/results/REPORT.md`.

This directory contains the complete investigation into the Vector Alpha Hypothesis for SDS quantization.

## Timeline and Results

### Experiment 01: Vector Alpha Hypothesis
**Purpose**: Test whether alpha should be a per-output-channel vector rather than a global scalar.

**Implementation**: `01_vector_alpha/vector_alpha_hypothesis.rs`

**Key Results**:
- 75.5% MSE improvement over scalar alpha on Mixed Gaussian data
- Discovered non-monotonic α vs A/B ratio pattern:
  - A/B < 0.5: α ≈ 0.17
  - 0.5 ≤ A/B < 1: α ≈ 0.56
  - A/B ≥ 1: α ≈ 0.00

**Output**: `01_vector_alpha/vector_alpha_analysis.csv` (64 channels)

---

### Experiment 02: Dimensionality Analysis
**Purpose**: Compare scalar vs vector vs matrix vs tensor alpha formulations.

**Implementation**: `02_dimensionality/tensor_alpha_hypothesis.rs`

**Key Results**:
- Scalar (1 param): MSE = 4.940 (baseline)
- **Vector (32 params): MSE = 2.108 (57.3% improvement)** ← OPTIMAL
- Matrix (1024 params): MSE = 4.527 (8.4% improvement, over-parameterized)
- Tensor (51,200 params): MSE = 4.853 (1.8% improvement, prohibitive)

**Conclusion**: Vector alpha is the sweet spot for parameter efficiency.

**Output**: `02_dimensionality/tensor_alpha_results.csv`

---

### Experiment 03: Real GPT-2 Network Testing
**Purpose**: Validate vector alpha hypothesis on production transformer weights from HuggingFace.

**Implementation**:
- `03_real_gpt2/download_gpt2_weights.py` - Downloads GPT-2 Small
- `03_real_gpt2/test_gpt2_vector_alpha.py` - Tests vector alpha optimization
- `03_real_gpt2/real_network_alpha.rs` - Realistic weight patterns (Rust)

**Key Results**:
- **97.1% average improvement** across 6 GPT-2 layers!
- 14,592 channels tested from layers 0, 5, and 11
- Pattern confirmed: 99.97% of channels optimized to α=0 (A/B >> 1)
- Only 5 channels had α>0 (all low A/B outliers)

**Output**:
- `03_real_gpt2/gpt2_vector_alpha_results.csv` - Summary
- `03_real_gpt2/gpt2_layer*_vector_alpha.csv` - Per-channel results

---

### Experiment 04: Diagnostic Analysis
**Purpose**: Fine-grained analysis of the GPT-2 results to understand anomalies.

**Implementation**:
- `04_diagnostics/experiments_1_2_3.py` - Experiments 1-3
- `04_diagnostics/experiment_5_fine_grid.py` - Fine-grained grid search

**Experiments Conducted**:

#### Experiment 1: Channel Position Analysis
**Question**: Are non-zero α channels in special positions or random?

**Result**: Random (0.034% of channels, scattered positions [20, 1338, 2055, 2358, 2387])

#### Experiment 2: A/B Ratio Distribution
**Question**: Do non-zero α channels have unusual A/B ratios?

**Result**: YES! All 5 non-zero channels are low A/B outliers (Z-scores: -2.16 to -4.31)

#### Experiment 3: Attention vs FFN Stratification
**Question**: Are non-zero α more common in certain layer types?

**Result**: NO (Attention: 0.037% vs FFN: 0.033%, negligible difference)

#### Experiment 5: Fine-Grained Grid Near Zero
**Question**: Is α=0 a true optimum or grid artifact?

**Result**: TRUE OPTIMUM (100% of 100 tested channels stayed at α=0 with 0.01 resolution)

**Output**: `04_diagnostics/experiment_5_fine_grid_results.csv`

---

## Overall Conclusion

The Vector Alpha Hypothesis is **strongly validated**:

1. **Vector alpha provides 57-97% improvement** over scalar alpha
2. **The pattern is clear**: α depends on per-channel A/B ratio
3. **Real networks confirm the theory**: 97% improvement on GPT-2
4. **The improvement is real**: α=0 is a true optimum, not a grid artifact
5. **Outliers validate the rule**: The 5 non-zero channels are all low A/B statistical outliers

This has significant implications for quantization-aware training and adaptive quantization schemes.

## Documentation

See `../docs/` for complete analysis:
- `FINAL_ALPHA_REPORT.md` - Complete technical investigation
- `ALPHA_HYPOTHESIS_SUMMARY.md` - Executive summary
- `VECTOR_ALPHA_HYPOTHESIS_RESULTS.md` - Detailed analysis
- `README_ALPHA_HYPOTHESIS.md` - Quick start guide
