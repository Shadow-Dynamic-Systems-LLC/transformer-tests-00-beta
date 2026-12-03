# Experiment 07: SQ-Split vs SQ-Unified Scaling Law Comparison

## Objective

Validate the theoretical SQ-Split vs SQ-Unified analysis against real model weights from three architecturally distinct transformers.

## Models Tested

| Model | Parameters | Architecture | Key Features |
|-------|------------|--------------|--------------|
| **GPT-2 Small** | 124M | Classic GPT | Combined QKV, LayerNorm, GELU |
| **TinyLlama-1.1B** | 1.1B | LLaMA 2 | GQA (8:1), RMSNorm, SiLU, RoPE |
| **SmolLM3-3B** | 3B | Modern LLaMA | GQA (4:1), Selective RoPE, High theta |

## Scaling Laws Under Test

### SQ-Split
```
s = A^α / B^(1-α)
```
- Two degrees of freedom (independent A and B exponents)
- Asymmetric: treats A and B differently
- Theoretically: 20x better quality at optimal α, but sensitive

### SQ-Unified
```
s = (A/B)^α
```
- One degree of freedom (ratio only)
- Symmetric in log-space
- Theoretically: 80x more robust to α choice

Where:
- `A = max|activations|` (global or per-channel)
- `B = max|weights|` (per output channel)
- `α ∈ [0, 1]`

## Experiment Design

### Protocol

1. **Load real weights** from HuggingFace models
2. **Generate calibration activations**: Gaussian with std = 1/√d_model
3. **For each projection layer**:
   - Compute per-channel A (activation max) and B (weight max)
   - Sweep α from 0.0 to 1.0 in 21 steps
   - Apply SQ-Split and SQ-Unified scaling
   - Quantize to 8-bit and measure reconstruction MSE
4. **Record metrics**:
   - Optimal α for each method
   - Best/worst MSE
   - Coefficient of Variation (robustness)
   - A/B ratio statistics

### Projections Tested

Per layer:
- **Attention**: Q, K, V, O projections
- **FFN**: up_proj, down_proj (+ gate_proj for LLaMA)

Total projections:
- GPT-2: 12 layers × 6 projections = 72
- TinyLlama: 22 layers × 7 projections = 154
- SmolLM3: 36 layers × 7 projections = 252

## Running the Experiment

### Prerequisites

```bash
cd experiments/07_scaling_comparison
uv venv .venv
source .venv/bin/activate
uv pip install torch transformers numpy
```

### Run All Models

```bash
python compare_scaling_laws.py
```

### Run Specific Model

```bash
python compare_scaling_laws.py --model gpt2
python compare_scaling_laws.py --model tinyllama
python compare_scaling_laws.py --model smollm3
```

### With Higher Alpha Granularity

```bash
python compare_scaling_laws.py --alpha-steps 51  # 0.00, 0.02, 0.04, ...
```

### Generate Visualizations

```bash
uv pip install matplotlib
python compare_scaling_laws.py --plot
# Or separately:
python plot_results.py results/
```

## Output Files

```
results/
├── projection_results.csv      # Per-projection detailed results
├── model_summaries.json        # Aggregate statistics per model
├── comparison_report.md        # Human-readable summary
├── model_comparison.png        # Bar charts (if --plot)
├── wins_breakdown.png          # Pie charts (if --plot)
└── quality_vs_robustness.png   # Trade-off scatter (if --plot)
```

## Metrics Explained

### Quality Metrics

| Metric | Description |
|--------|-------------|
| `best_mse` | Lowest MSE achieved at optimal α |
| `worst_mse` | Highest MSE across all α values |
| `mse_range` | worst_mse - best_mse |

### Robustness Metrics

| Metric | Description |
|--------|-------------|
| `cov` | Coefficient of Variation = std(MSE) / mean(MSE) |
| | Lower = more robust to α choice |

### A/B Ratio Metrics

| Metric | Description |
|--------|-------------|
| `ab_ratio_mean` | Mean of A/B across channels |
| `pct_ab_gt_1` | % of channels with A/B > 1 |
| | High % suggests α=0 is optimal |

## Expected Results

Based on synthetic data analysis:

| Aspect | SQ-Split | SQ-Unified |
|--------|----------|------------|
| Best MSE | **Lower** (20x) | Higher |
| Robustness | Lower (sensitive) | **Higher** (80x) |
| Optimal α | ~1.0 | ~0.5 |
| Safe α range | [0.95, 1.0] narrow | [0.4, 0.6] wide |

## Hypotheses to Validate

1. **A/B Ratio Pattern**: Most channels have A/B >> 1 (activations dominate)
2. **Optimal α**: SQ-Split prefers α ≈ 1.0, SQ-Unified prefers α ≈ 0.5
3. **Robustness**: SQ-Unified CoV should be ~80x lower than SQ-Split
4. **Architecture Independence**: Pattern should hold across GPT-2, LLaMA, SmolLM3

## Extending the Experiment

### Add New Model

1. Add configuration to `MODEL_CONFIGS` in `compare_scaling_laws.py`
2. Implement weight extraction function if architecture differs
3. Run: `python compare_scaling_laws.py --model new_model`

### Test Different Bit Widths

```bash
python compare_scaling_laws.py --bits 4   # 4-bit quantization
python compare_scaling_laws.py --bits 16  # 16-bit (sanity check)
```

### Use Real Activations

Modify `run_projection_experiment()` to load actual model activations from a calibration dataset instead of synthetic Gaussian.

## References

- `docs/COMPARISON_GUIDE.md`: Theoretical analysis of SQ-Split vs SQ-Unified
- `docs/COMPARISON_RESULTS.md`: Results on synthetic data
- `docs/FINAL_ALPHA_REPORT.md`: Vector alpha hypothesis validation
- `SDS-QNT.md`: Formal specification of scaling laws
