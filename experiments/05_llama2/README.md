# TinyLlama Vector Alpha Testing (Experiment 5)

> **Historical premise withdrawn (2026-07-12).** The GPT-2 97.1%/α=0 result
> this experiment sought to generalize was invalid. The corrected TinyLlama
> driver has not been rerun because its local weight arrays are absent.

## Overview
Tests vector alpha hypothesis on TinyLlama-1.1B to validate whether the pattern discovered on GPT-2 (97.1% improvement) generalizes to Llama 2 architecture.

## Architecture Differences: GPT-2 vs Llama 2

| Component | GPT-2 | TinyLlama (Llama 2) |
|-----------|-------|---------------------|
| **Attention** | Multi-Head Attention (MHA) | Grouped-Query Attention (GQA) |
| **Normalization** | LayerNorm | RMSNorm |
| **Activation** | GELU | SwiGLU (gated) |
| **Position** | Learned embeddings | Rotary Position Embeddings (RoPE) |
| **FFN Structure** | 2 layers (up, down) | 3 layers (gate, up, down) |
| **Size** | 124M parameters | 1.1B parameters |

## Hypothesis

If vector alpha is a fundamental property of quantization (not architecture-specific), we should see:
- Similar improvement percentage (~97%)
- Similar α=0 dominance (~99.97% of channels)
- Similar A/B ratio pattern

## Files

- `download_tinyllama_weights.py` - Downloads TinyLlama from HuggingFace
- `test_tinyllama_vector_alpha.py` - Tests vector alpha optimization
- `tinyllama_*.npy` - Weight matrices (gitignored, ~220MB)
- `tinyllama_vector_alpha_results.csv` - Summary results
- `tinyllama_per_channel_results.csv` - Per-channel alpha values

## Running the Experiment

```bash
cd experiments/05_llama2

# Download weights (requires transformers, torch)
python3 download_tinyllama_weights.py

# Run vector alpha tests
python3 test_tinyllama_vector_alpha.py
```

## Expected Output

The test exports 21 weight matrices from 3 layers (0, 11, 21):
- Per layer: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Total channels tested: ~22,000 (varies by projection)

## Key Validation Questions

1. **Does improvement match GPT-2?** (97% vs ?)
2. **Does α=0 dominate?** (99.97% vs ?)
3. **Do outliers have low A/B ratios?** (Z-score < -2)
4. **Is the pattern architecture-agnostic?**

## Results

**Status**: ✗ DIVERGENT - Pattern does not generalize to Llama 2 architecture

### Summary Statistics

| Metric | GPT-2 (124M) | TinyLlama (1.1B) |
|--------|--------------|------------------|
| **Average Improvement** | 97.1% | 0.3% |
| **α=0 Channels** | 99.97% | 8.13% |
| **Total Channels** | 14,592 | 53,760 |
| **A/B Ratio Range** | High (>>1) | Low (0.4-9.5) |

### Key Findings

1. **Minimal improvement** (0.3% vs 97.1%) - Vector alpha provides negligible benefit on TinyLlama
2. **Distributed α values** - Only 8% at α=0 vs 99.97% for GPT-2
3. **Low A/B ratios** - Most channels have A/B < 10, unlike GPT-2's high ratios
4. **Architecture-dependent** - Different normalization (RMSNorm vs LayerNorm) likely causes divergence

### Possible Explanations

1. **RMSNorm** changes activation distributions vs LayerNorm
2. **Synthetic activations** (random normals) don't match real inference patterns
3. **Grouped-Query Attention** (4 KV heads vs 32 Q heads) creates different weight statistics
4. **SwiGLU gating** affects FFN distributions differently than GELU
5. **Model scale** (1.1B vs 124M) may require different quantization strategies

### Implications

- **Calibration is mandatory** - Cannot assume GPT-2 pattern generalizes
- **Architecture-specific optimization** - Need different strategies per model family
- **Real activations needed** - Synthetic data insufficient for accurate calibration
- **Vector alpha still valid** - Infrastructure supports both high/low improvement cases

### Next Steps

1. Test with real activation samples (not synthetic)
2. Compare RMSNorm vs LayerNorm quantization behavior
3. Investigate if different α patterns emerge with actual inference data
4. Build calibration system that adapts to observed statistics
