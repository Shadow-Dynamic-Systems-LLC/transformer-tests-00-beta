# SQ-Split vs SQ-Unified Scaling Laws: Empirical Comparison

This package contains code and data for the paper:

> **Empirical Comparison of SQ-Split and SQ-Unified Scaling Laws for Quantized Transformer Inference**

## Key Finding

On real transformer weights, **SQ-Split and SQ-Unified achieve identical quality and robustness**, contrary to theoretical predictions of 20× quality and 80× robustness trade-offs.

## Contents

```
paper/
├── README.md                    # This file
├── scaling_laws_comparison.md   # Full paper
├── scaling_comparison.py        # Reusable experiment code
└── data/
    ├── gpt2.json               # GPT-2 results
    ├── tinyllama.json          # TinyLlama results
    └── smollm3.json            # SmolLM3 results
```

## Quick Start

```bash
# Install dependencies
pip install torch transformers numpy accelerate

# Run on GPT-2
python scaling_comparison.py --model gpt2 --output results.json

# Run on TinyLlama
python scaling_comparison.py --model tinyllama --output results.json

# Run on custom model
python scaling_comparison.py --model meta-llama/Llama-2-7b-hf --type llama --d-model 4096
```

## Results Summary

| Model | A/B Ratio | Split MSE | Unified MSE | Quality Ratio |
|-------|-----------|-----------|-------------|---------------|
| GPT-2 | 0.38 | 6.68e-05 | 6.68e-05 | **1.00×** |
| TinyLlama | 1.44 | 8.84e-07 | 8.84e-07 | **1.00×** |
| SmolLM3 | 1.49 | 8.07e-07 | 8.07e-07 | **1.00×** |

| Model | Split CoV | Unified CoV | Robustness Ratio |
|-------|-----------|-------------|------------------|
| GPT-2 | 80.4% | 80.4% | **1.00×** |
| TinyLlama | 78.0% | 78.0% | **1.00×** |
| SmolLM3 | 74.6% | 74.6% | **1.00×** |

## Reproduction

To reproduce all experiments:

```bash
python scaling_comparison.py --model gpt2 --alpha-steps 11 --samples 64 --output data/gpt2.json
python scaling_comparison.py --model tinyllama --alpha-steps 11 --samples 64 --output data/tinyllama.json
python scaling_comparison.py --model smollm3 --alpha-steps 11 --samples 64 --output data/smollm3.json
```

## Citation

```bibtex
@misc{scaling_comparison_2026,
  title={Empirical Comparison of SQ-Split and SQ-Unified Scaling Laws for Quantized Transformer Inference},
  year={2026},
  note={Available at: experiments/07_scaling_comparison/paper/}
}
```

## License

MIT
