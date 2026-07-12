# Evaluation Guide for SDS Quantization

> **Alpha baseline correction (2026-07-12):** Do not use the historical
> 57–97% or α=0 claims as evaluation priors. Output-weight scaling must include
> α=1/direct per-channel quantization as its baseline, and contracted-channel
> alpha must be evaluated on held-out activations. See
> `results/alpha-rerun-20260711.md` and
> `experiments/01c_contracted_alpha/results/REPORT.md`.

This guide describes how to evaluate quantization quality and compare the SQ-Split and SQ-Unified scaling families. It expands on the key evaluation questions for the SDS quantization system.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Evaluation Metrics](#2-key-evaluation-metrics)
3. [Comparing Scaling Families](#3-comparing-scaling-families)
4. [Alpha Sensitivity Analysis](#4-alpha-sensitivity-analysis)
5. [Distribution Analysis](#5-distribution-analysis)
6. [Running Evaluations](#6-running-evaluations)
7. [Interpreting Results](#7-interpreting-results)

---

## 1. Overview

The SDS quantization system provides two scaling families:

- **SQ-Split**: `s_j = A_j^α / B_j^(1-α)` — Asymmetric, depends on absolute magnitudes
- **SQ-Unified**: `s_j = (A_j / B_j)^α` — Symmetric in log-space, depends on ratio A/B

Evaluation focuses on understanding:
- Which family produces lower reconstruction error?
- Which is more robust to α choice?
- How do different weight/activation distributions affect performance?

---

## 2. Key Evaluation Metrics

### 2.1 Mean Squared Error (MSE)

The primary metric for quantization quality:

```
MSE = (1/n) * Σ(X·W - X̂'·Ŵ')²
```

Where:
- `X·W` is the original product
- `X̂'·Ŵ'` is the product after scaling, quantization, and dequantization

**Lower MSE = Better quantization quality**

### 2.2 Product Ratio (ratio_max_XW)

Measures how well the scaling preserves the dynamic range:

```
ratio_max_XW = max|X'·W'| / max|X·W|
```

- Ideal value: 1.0 (perfect preservation)
- Values >> 1: Amplification (risk of overflow)
- Values << 1: Attenuation (loss of precision)

### 2.3 Scaled Tensor Maxima

Individual tensor analysis after scaling:

- `max_X_prime = max|X/s|` — Activation range after scaling
- `max_W_prime = max|W·s|` — Weight range after scaling

These should both fit within the quantization range `Q_max = 2^(k-1) - 1`.

---

## 3. Comparing Scaling Families

### 3.1 Questions to Answer

| Question | How to Measure |
|----------|----------------|
| Does one family systematically produce lower reconstruction error? | Compare MSE across multiple α values |
| Is one more stable across α (flatter curve, fewer spikes)? | Plot MSE vs α, measure variance |
| Which family handles outliers better? | Test on mixed-distribution data |

### 3.2 Expected Patterns

**SQ-Split:**
- Can achieve very low MSE at optimal α
- Highly sensitive to α choice (20x variation)
- Performance depends on absolute magnitudes of A and B

**SQ-Unified:**
- More consistent MSE across α range
- 80x more robust to α choice than SQ-Split
- Performance depends on A/B ratio (relative balance)

### 3.3 Trade-off Summary

| Property | SQ-Split | SQ-Unified |
|----------|----------|------------|
| Best-case MSE | 20x better | Baseline |
| α Robustness | Poor | Excellent |
| Calibration requirement | Critical | Tolerant |
| Production recommendation | With vector α | Default choice |

---

## 4. Alpha Sensitivity Analysis

### 4.1 MSE vs α Curves

Generate MSE values for α ∈ [0.0, 0.125, 0.25, ..., 1.0]:

```bash
cargo run --example compare --release
```

**What to look for:**
- Shape of the curve (U-shaped, monotonic, flat?)
- Location of minimum (optimal α)
- Variance across α range (stability indicator)

### 4.2 ratio_max_XW vs α

For **SQ-Split**, ratio_max_XW depends on absolute A·B values:
- Large A, small B → ratio increases with α
- Small A, large B → ratio decreases with α

For **SQ-Unified**, ratio_max_XW depends on A/B ratio:
- A/B > 1 → ratio increases with α
- A/B < 1 → ratio decreases with α
- A/B ≈ 1 → ratio stable across α

### 4.3 Vector Alpha Discovery

The key finding from experiments: **α should be per-channel, not global**.

Pattern from GPT-2 analysis (14,592 channels):
- A/B < 0.5 → α ≈ 0.17
- 0.5 ≤ A/B < 1 → α ≈ 0.56
- A/B ≥ 1 → α ≈ 0.00 (99.97% of channels)

---

## 5. Distribution Analysis

### 5.1 max_X_prime / max_W_prime Distributions

After scaling, examine the distribution of scaled tensor maxima:

**Questions:**
- Are there α ranges where one side regularly "blows up"?
- Is the distribution balanced (both tensors use similar range)?
- Are there outlier channels requiring special handling?

**What to look for:**
- `max_X_prime >> Q_max`: Activations will clip (information loss)
- `max_W_prime >> Q_max`: Weights will clip (information loss)
- One side consistently near Q_max while other is small: Imbalanced scaling

### 5.2 Data Generation Modes

Test with different distribution types:

| Mode | Characteristics | Expected Challenge |
|------|-----------------|-------------------|
| Gaussian | Normal distribution | Baseline behavior |
| Uniform | Flat distribution | Different dynamic range |
| Mixed | Combination | Outlier sensitivity |
| Sparse | Many zeros | Zero-handling |

---

## 6. Running Evaluations

### 6.1 Basic Comparison

```bash
# Run the main comparison
cargo run --release

# Output shows MSE for both families across α values
```

### 6.2 Deep Comparison Analysis

```bash
# Comprehensive comparison with multiple metrics
cargo run --example compare --release

# Export data to CSV for external analysis
cargo run --example export_csv --release
```

### 6.3 Vector Alpha Experiments

```bash
# Run vector alpha hypothesis test
cd experiments/01_vector_alpha
cargo run --example vector_alpha_hypothesis --release

# Test on real GPT-2 weights
cd experiments/03_real_gpt2
python download_gpt2_weights.py
python test_gpt2_vector_alpha.py
```

### 6.4 Programmatic Evaluation

```rust
use sds_quantization::{
    compare_scaling_families,
    analyze_alpha_sensitivity,
    print_comparison_report,
};

// Generate comparison report
let report = compare_scaling_families(
    batch_size, input_dim, output_dim,
    GenerationMode::MixedGaussian,
    seed
);
print_comparison_report(&report);

// Analyze α sensitivity
let sensitivity = analyze_alpha_sensitivity(&x, &w, bits);
println!("Optimal α: {}", sensitivity.optimal_alpha);
println!("MSE variance: {}", sensitivity.mse_variance);
```

---

## 7. Interpreting Results

### 7.1 Choosing a Scaling Family

**Use SQ-Unified when:**
- You cannot calibrate α precisely
- Robustness is more important than peak performance
- Working with new/unknown architectures

**Use SQ-Split when:**
- Per-channel vector α is available
- Maximum quality is required
- Calibration data is representative

### 7.2 Diagnosing Problems

| Symptom | Likely Cause | Solution |
|---------|--------------|----------|
| MSE increases monotonically with α | A/B >> 1 for most channels | Use α near 0 |
| MSE has sharp spike at certain α | Outlier channels | Use vector α or percentile clipping |
| SQ-Split much worse than SQ-Unified | Poor α calibration | Switch to SQ-Unified or recalibrate |
| High MSE for both families | Bit-width too low | Increase bits or use mixed precision |

### 7.3 Architecture-Specific Considerations

Different model architectures show different patterns:

**GPT-2 (LayerNorm, GELU):**
- 97.1% improvement with vector α
- Most channels have A/B >> 1, optimal α ≈ 0

**TinyLlama (RMSNorm, SwiGLU):**
- Only 0.3% improvement with vector α
- Different activation distribution due to architecture

**Recommendation:** Always validate on representative data from the target architecture.

---

## References

- `COMPARISON_GUIDE.md` — Detailed SQ-Split vs SQ-Unified analysis
- `experiments/README.md` — Complete experiment documentation
- `docs/FINAL_ALPHA_REPORT.md` — Vector alpha investigation results
- `SDS-QNT.md` — Mathematical specification of scaling laws
- `SDS-CAL.md` — Calibration requirements and validation protocol

---

## Quick Reference

```bash
# Full test suite
cargo test

# Comparison examples
cargo run --release                           # Basic comparison
cargo run --example compare --release         # Deep analysis
cargo run --example export_csv --release      # Export metrics

# Vector alpha experiments
cd experiments/03_real_gpt2 && python test_gpt2_vector_alpha.py
```

**Key Insight:** Vector alpha (per-channel) provides 57-97% improvement over scalar alpha. Always use vector α for production deployments.
