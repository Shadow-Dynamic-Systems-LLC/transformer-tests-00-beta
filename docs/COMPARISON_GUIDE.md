# SQ-Split vs SQ-Unified: Comprehensive Comparison Guide

This guide explains how to compare and choose between the two scaling families.

## Quick Summary

### SQ-Split: `s = A^α / B^(1-α)`
- **Best for**: Maximum quality when α can be carefully tuned
- **Advantage**: Lower MSE at optimal α (20-30x better on mixed data)
- **Disadvantage**: Very sensitive to α choice (CoV: 166%)
- **Optimal α**: Usually 0.9-1.0
- **Computational cost**: Slightly slower (2 power operations)

### SQ-Unified: `s = (A/B)^α`
- **Best for**: Production deployments requiring robustness
- **Advantage**: Very robust to α choice (CoV: 2%)
- **Disadvantage**: Higher MSE at any single α
- **Optimal α**: Usually 0.4-0.6
- **Computational cost**: Faster (1 division + 1 power)

## Key Findings

### 1. Quality vs Robustness Trade-off

```
SQ-Split at α=1.0:    MSE = 0.016  (best quality)
SQ-Unified at α=0.5:  MSE = 0.330  (robust choice)

Trade-off: 20.9x better quality vs 80.7x better robustness
```

### 2. Alpha Sensitivity

**SQ-Split:**
- MSE range: 0.016 to 20.6 (130,000% variation!)
- Coefficient of variation: 166%
- Interpretation: CRITICAL to get α right

**SQ-Unified:**
- MSE range: 0.330 to 0.354 (7% variation)
- Coefficient of variation: 2%
- Interpretation: Almost any α works reasonably well

### 3. Distribution-Specific Performance

| Distribution | Winner | Advantage | Best α (Split) | Best α (Unified) |
|--------------|--------|-----------|----------------|------------------|
| Gaussian N(0,1) | Split | 1.8x | 1.000 | 0.656 |
| Mixed Gaussian | Split | 30.6x | 1.000 | 0.494 |

**Conclusion**: SQ-Split dominates when properly tuned, especially on mixed-scale data.

### 4. Performance Characteristics

- **Computation time**: SQ-Unified is ~1.2x faster
- **Memory**: Both identical
- **Parallelization**: Both identical

## Running Comparisons

### Basic Comparison

```bash
cargo run --example compare --release
```

This runs a comprehensive analysis showing:
- Per-alpha metrics
- Performance benchmarks
- Alpha sensitivity analysis
- Distribution comparisons
- Practical recommendations

### Export Data for Analysis

```bash
cargo run --example export_csv --release
```

Generates 4 CSV files:
1. `detailed_metrics.csv` - All metrics per alpha
2. `alpha_sensitivity.csv` - MSE curves
3. `distribution_comparison.csv` - Cross-distribution results
4. `summary_statistics.csv` - Aggregate stats

### Programmatic Usage

```rust
use sds_quantization::{
    compare_scaling_families,
    analyze_alpha_sensitivity,
    compare_distributions,
    generate_channel_batch,
    GenerationMode,
};

// Generate test data
let (x, w) = generate_channel_batch(32, 128, 128, GenerationMode::GaussianMixed, Some(42));

// Compare across alpha values
let alpha_grid: Vec<f32> = (0..=20).map(|i| i as f32 / 20.0).collect();
let report = compare_scaling_families(&x, &w, &alpha_grid, 8);

println!("Best SQ-Split:   α={:.3}, MSE={:.6}",
         report.best_alpha_split, report.best_mse_split);
println!("Best SQ-Unified: α={:.3}, MSE={:.6}",
         report.best_alpha_unified, report.best_mse_unified);

// Analyze sensitivity
let (split_sens, unified_sens) = analyze_alpha_sensitivity(&x, &w, &alpha_grid, 8);
println!("Split robustness:   CoV={:.1}%", 100.0 * split_sens.coefficient_of_variation);
println!("Unified robustness: CoV={:.1}%", 100.0 * unified_sens.coefficient_of_variation);
```

## Understanding the Metrics

### Quality Metrics

**MSE (Mean Squared Error)**
- Lower is better
- Measures reconstruction accuracy
- Formula: `mean((Y_fp - Y_reconstructed)^2)`

**MSE Ratio**
- `unified_mse / split_mse`
- > 1.0 means Split is better
- < 1.0 means Unified is better

### Dynamic Range Metrics

**Range Balance**: `max(X') / max(W')`
- Ideal value: ~1.0 (balanced quantization)
- Too high: Weights under-utilized
- Too low: Activations under-utilized

**Scale Mean/Std**
- Shows distribution of scale factors
- Higher std = more heterogeneous scaling

### Performance Metrics

**Time (nanoseconds)**
- Measures scaling computation time
- Does NOT include quantization time
- Typical: 1000-5000 ns

**Speedup**
- `time_split / time_unified`
- > 1.0 means Unified is faster

### Sensitivity Metrics

**Coefficient of Variation (CoV)**
- `std(MSE) / mean(MSE)`
- Lower = more robust to α choice
- Critical for production systems

**MSE Range**
- `max(MSE) - min(MSE)`
- Shows worst-case performance difference

## Decision Framework

### Choose SQ-Split when:

1. ✅ You can afford careful α calibration
2. ✅ Maximum quality is critical
3. ✅ Working with mixed-scale data
4. ✅ Have validation data for tuning
5. ✅ Can tolerate occasional retuning

**Recommended α**: Start with 1.0, tune in range [0.9, 1.0]

### Choose SQ-Unified when:

1. ✅ Deploying to production without retuning
2. ✅ Need consistent performance across datasets
3. ✅ Computational efficiency matters
4. ✅ Limited calibration data
5. ✅ Robustness > absolute quality

**Recommended α**: 0.5 (works well for most cases)

### Hybrid Approach:

```rust
// Use Split for quality during development
let alpha_split = 1.0;
let dev_results = evaluate_scaling_family(&x_dev, &w_dev, &[alpha_split], 8, ScalingVariant::Split);

// Use Unified for production robustness
let alpha_unified = 0.5;
let prod_results = evaluate_scaling_family(&x_prod, &w_prod, &[alpha_unified], 8, ScalingVariant::Unified);
```

## Mathematical Intuition

### Why is SQ-Split sensitive?

At α=0: `s = 1/B` (only weights scaled)
At α=1: `s = A` (only activations scaled)

The formula has **two degrees of freedom** (A and B powers), creating a complex response surface.

### Why is SQ-Unified robust?

At α=0: `s = 1` (no scaling)
At α=1: `s = A/B` (ratio scaling)

The formula depends on **ratio only**, reducing complexity. The ratio A/B is more stable across datasets than absolute values.

### Geometric Interpretation

**SQ-Split**: Navigates a 2D manifold in (A, B) space
- Sensitive to both dimensions
- Can achieve better fit when calibrated

**SQ-Unified**: Projects onto 1D ratio line
- Loses some degrees of freedom
- Gains stability from dimensionality reduction

## Visualization Examples

### Plot MSE vs Alpha

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('alpha_sensitivity.csv')

plt.figure(figsize=(10, 6))
plt.plot(df['alpha'], df['mse_split'], 'b-', label='SQ-Split', linewidth=2)
plt.plot(df['alpha'], df['mse_unified'], 'r--', label='SQ-Unified', linewidth=2)
plt.xlabel('Alpha (α)', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.title('Quantization Error vs Alpha Parameter', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.yscale('log')  # Log scale shows the difference better
plt.savefig('mse_vs_alpha.png', dpi=300, bbox_inches='tight')
```

### Compare Distributions

```python
df = pd.read_csv('distribution_comparison.csv')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# MSE comparison
x = range(len(df))
width = 0.35
ax1.bar([i - width/2 for i in x], df['split_avg_mse'], width, label='SQ-Split')
ax1.bar([i + width/2 for i in x], df['unified_avg_mse'], width, label='SQ-Unified')
ax1.set_ylabel('Average MSE')
ax1.set_title('Quality Comparison')
ax1.set_xticks(x)
ax1.set_xticklabels(df['distribution'], rotation=45, ha='right')
ax1.legend()
ax1.set_yscale('log')

# Optimal alpha comparison
ax2.bar([i - width/2 for i in x], df['split_best_alpha'], width, label='SQ-Split')
ax2.bar([i + width/2 for i in x], df['unified_best_alpha'], width, label='SQ-Unified')
ax2.set_ylabel('Optimal α')
ax2.set_title('Best Alpha Values')
ax2.set_xticks(x)
ax2.set_xticklabels(df['distribution'], rotation=45, ha='right')
ax2.legend()
ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('distribution_comparison.png', dpi=300, bbox_inches='tight')
```

## Advanced Analysis

### Sensitivity Surface

```rust
// Generate 2D sensitivity map
let alpha_range: Vec<f32> = (0..=20).map(|i| i as f32 / 20.0).collect();
let mut sensitivity_map = Vec::new();

for trial in 0..50 {
    let (x, w) = generate_channel_batch(32, 128, 128, GenerationMode::GaussianMixed, Some(trial));
    let report = compare_scaling_families(&x, &w, &alpha_range, 8);
    sensitivity_map.push(report);
}

// Analyze consistency across trials
```

### Performance Profiling

```rust
use std::time::Instant;

let iterations = 1000;

let start = Instant::now();
for _ in 0..iterations {
    let _ = sq_split(&a, &b, alpha);
}
let time_split = start.elapsed().as_nanos() / iterations;

let start = Instant::now();
for _ in 0..iterations {
    let _ = sq_unified(&a, &b, alpha);
}
let time_unified = start.elapsed().as_nanos() / iterations;

println!("Per-call overhead: Split={} ns, Unified={} ns", time_split, time_unified);
```

## Testing Your Own Data

```rust
// Load your data
let x = ...; // Your activation data
let w = ...; // Your weight data

// Quick comparison
let alpha_grid = vec![0.0, 0.25, 0.5, 0.75, 1.0];
let report = compare_scaling_families(&x, &w, &alpha_grid, 8);

// Check which is better for your data
if report.best_mse_split < report.best_mse_unified {
    println!("Use SQ-Split with α = {}", report.best_alpha_split);
} else {
    println!("Use SQ-Unified with α = {}", report.best_alpha_unified);
}

// Check robustness
if report.alpha_sensitivity_split < report.alpha_sensitivity_unified {
    println!("Split is more robust for your data");
} else {
    println!("Unified is more robust for your data");
}
```

## Conclusion

**TL;DR:**
- **SQ-Split**: Best quality, requires careful tuning (α~1.0)
- **SQ-Unified**: Best robustness, works well anywhere (α~0.5)
- **Choose based on**: Your tolerance for calibration vs need for robustness
- **Performance**: SQ-Unified is ~20% faster
- **Distribution dependence**: SQ-Split much better on mixed-scale data

Run the comparison tools on your specific data to make the final decision!
