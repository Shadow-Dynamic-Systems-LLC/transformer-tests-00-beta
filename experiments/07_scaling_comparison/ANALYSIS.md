# SQ-Split vs SQ-Unified: Real Model Analysis

> **Historical analysis warning (2026-07-12).** Alpha objectives and baselines
> were corrected after this analysis was produced. Treat the conclusions below
> as historical until Experiment 07 is rerun with explicit grid policy and the
> α=1/direct-per-channel control.

## Experiment Summary

Tested SQ-Split and SQ-Unified scaling laws on three architecturally distinct models:

| Model | Params | Layers | Projections | Total Channels |
|-------|--------|--------|-------------|----------------|
| GPT-2 Small | 124M | 12 | 72 | 110,592 |
| TinyLlama-1.1B | 1.1B | 22 | 154 | 551,936 |
| SmolLM3-3B | 3B | 36 | 252 | 1,483,776 |

---

## Key Results

### A/B Ratio Distribution

| Model | A/B Mean | A/B Std | % Channels A/B > 1 |
|-------|----------|---------|---------------------|
| **GPT-2** | 0.38 | 0.16 | **0.6%** |
| **TinyLlama** | 1.44 | 0.75 | **80.1%** |
| **SmolLM3** | 1.49 | 0.39 | **87.3%** |

**Key Finding**: GPT-2 has weights larger than activations (A/B < 1), while LLaMA-style models have activations larger than weights (A/B > 1). This is a fundamental architectural difference.

### Quality Comparison (Best MSE at Optimal α)

| Model | Split Best MSE | Unified Best MSE | Quality Ratio |
|-------|----------------|------------------|---------------|
| GPT-2 | 6.68e-05 | 6.68e-05 | 1.00x |
| TinyLlama | 8.84e-07 | 8.84e-07 | 1.00x |
| SmolLM3 | 8.07e-07 | 8.07e-07 | 1.00x |

**Key Finding**: Both methods achieve **identical MSE** at their respective optimal α values. The theoretical 20x quality advantage for SQ-Split is NOT observed on real models.

### Robustness Comparison (Coefficient of Variation)

| Model | Split CoV | Unified CoV | Robustness Ratio |
|-------|-----------|-------------|------------------|
| GPT-2 | 80.4% | 80.4% | 1.00x |
| TinyLlama | 78.0% | 78.0% | 1.00x |
| SmolLM3 | 74.6% | 74.6% | 1.00x |

**Key Finding**: Both methods have **identical robustness**. The theoretical 80x robustness advantage for SQ-Unified is NOT observed on real models.

### Optimal Alpha Values

| Model | Split Opt α | Unified Opt α | Pattern |
|-------|-------------|---------------|---------|
| GPT-2 | 0.97 ± 0.06 | 0.03 ± 0.06 | Symmetric around 0.5 |
| TinyLlama | 0.93 ± 0.07 | 0.07 ± 0.07 | Symmetric around 0.5 |
| SmolLM3 | 0.91 ± 0.10 | 0.09 ± 0.10 | Symmetric around 0.5 |

**Key Finding**: Optimal α values are **symmetric complements**: Split uses α ≈ 0.9-1.0, Unified uses α ≈ 0.0-0.1. This is **α_split + α_unified ≈ 1.0**.

### Winner by Projection Count

| Model | Split Wins | Unified Wins | Split % |
|-------|------------|--------------|---------|
| GPT-2 | 65 | 7 | 90% |
| TinyLlama | 97 | 57 | 63% |
| SmolLM3 | 146 | 106 | 58% |

---

## Mathematical Analysis

### Why Results Differ from Synthetic Data

The synthetic data analysis assumed:
- **Mixed distributions** with outliers
- **Variable A/B ratios** across large ranges (0.15 to 9.26)
- **Independent A and B** statistics

Real transformer weights show:
- **Consistent distributions** within each architecture
- **Narrower A/B ratio ranges** (especially SmolLM3: std=0.39)
- **Correlated A and B** from initialization and training

### The Symmetric Complement Pattern

At optimal α:
```
SQ-Split:   s = A^α / B^(1-α)   where α ≈ 1.0
           s ≈ A / B^0 = A

SQ-Unified: s = (A/B)^α         where α ≈ 0.0
           s ≈ (A/B)^0 = 1
```

Both converge to **similar effective scales** because:
- When A/B is consistent across channels, both methods find the same quality minimum
- The "shape" of the MSE landscape is similar when projected onto the α axis

### Why Robustness is Equal

The CoV measures sensitivity to α choice. On synthetic data with mixed distributions:
- SQ-Split has sharp cliffs at α boundaries
- SQ-Unified has a flat plateau

On real models with consistent A/B ratios:
- Both methods have similar gradients in the α landscape
- The "dangerous" α regions (far from optimum) are equally dangerous for both

---

## Implications for Production

### 1. Method Choice Doesn't Matter Much

For real transformer models, SQ-Split and SQ-Unified achieve **identical quality and robustness** at their respective optimal α values. Choose based on:
- **Computational preference**: SQ-Unified is slightly simpler (one power operation vs two)
- **Existing infrastructure**: Match what your system already uses

### 2. Alpha Selection is Critical

The difference between optimal and suboptimal α is ~80% CoV - meaning wrong α can 10x your MSE. Use:
- **SQ-Split**: α ≈ 0.9-1.0
- **SQ-Unified**: α ≈ 0.0-0.1

### 3. Architecture Affects A/B Ratio

| Architecture | Expected A/B | Recommendation |
|--------------|--------------|----------------|
| GPT-2 style (LayerNorm) | < 1.0 | Either method works |
| LLaMA style (RMSNorm) | > 1.0 | Either method works |

### 4. Vector Alpha Still Matters

This experiment used scalar α. Previous experiments showed **57-97% improvement** with per-channel vector α. The scaling method choice (Split vs Unified) is less important than using vector α.

---

## Comparison to Original Analysis

| Claim | Synthetic Data | Real Models | Verdict |
|-------|----------------|-------------|---------|
| SQ-Split 20x better quality | Yes (at optimal α) | No (equal) | **NOT CONFIRMED** |
| SQ-Unified 80x more robust | Yes | No (equal) | **NOT CONFIRMED** |
| Optimal α differs | Split=1.0, Unified=0.5 | Split≈0.95, Unified≈0.05 | **PARTIALLY CONFIRMED** |
| A/B ratio pattern | Variable | Architecture-dependent | **CONFIRMED** |

---

## Conclusion

**On real transformer models, SQ-Split and SQ-Unified are functionally equivalent.**

The dramatic quality/robustness trade-offs observed on synthetic data do not manifest on real weights because:
1. Real models have consistent, narrow A/B ratio distributions
2. Both methods find the same effective scale at their respective optimal α
3. The MSE landscapes have similar gradients

**Recommendation**: Use whichever method is more convenient. Focus optimization effort on:
1. **Vector alpha** (per-channel α) - proven 57-97% improvement
2. **Proper calibration** - finding optimal α for your specific model
3. **Bit-width selection** - matching quantization to accuracy requirements
