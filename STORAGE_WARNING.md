# Storage Warning: Model Weights Location

This project downloads and stores large model weights in multiple locations. Be aware of storage requirements before running evaluations.

## HuggingFace Model Cache

HuggingFace transformers caches downloaded models in:

```
~/.cache/huggingface/hub/
```

**Approximate sizes:**
| Model | Size |
|-------|------|
| GPT-2 Small | ~550 MB |
| GPT-2 Medium | ~1.5 GB |
| GPT-2 Large | ~3.3 GB |
| GPT-2 XL | ~6.4 GB |
| TinyLlama-1.1B | ~4.4 GB |
| SmolLM3-3B | ~12 GB |

To clear the HuggingFace cache:
```bash
rm -rf ~/.cache/huggingface/hub/
```

## Exported NumPy Weights (.npy)

The `export_weights.py` script exports weights to `.npy` format for the Rust ternary inference engine. Default location:

```
experiments/06_model_evaluation/weights/{model_name}/
```

**Structure:**
```
weights/
├── gpt2/
│   ├── metadata.json
│   ├── wte.weight.npy          # Token embeddings
│   ├── wpe.weight.npy          # Position embeddings
│   ├── ln_f.weight.npy         # Final layer norm
│   ├── ln_f.bias.npy
│   └── layer_{0..11}/          # Per-layer weights
│       ├── attn_ln.weight.npy
│       ├── q_proj.weight.npy
│       ├── k_proj.weight.npy
│       ├── v_proj.weight.npy
│       ├── o_proj.weight.npy
│       ├── ffn_ln.weight.npy
│       ├── up_proj.weight.npy
│       └── down_proj.weight.npy
├── tinyllama/
│   └── ...
└── smollm3/
    └── ...
```

**Approximate .npy sizes (float32):**
| Model | Size |
|-------|------|
| GPT-2 Small | ~500 MB |
| GPT-2 Medium | ~1.4 GB |
| TinyLlama-1.1B | ~4.2 GB |
| SmolLM3-3B | ~11 GB |

To clear exported weights:
```bash
rm -rf experiments/06_model_evaluation/weights/
```

## Total Storage Requirements

Running full evaluation suite with all models requires approximately:
- HuggingFace cache: ~28 GB
- Exported .npy weights: ~17 GB
- **Total: ~45 GB**

For minimal testing (GPT-2 Small only):
- HuggingFace cache: ~550 MB
- Exported .npy weights: ~500 MB
- **Total: ~1 GB**

## Recommendations

1. **Run one model at a time** to avoid RAM exhaustion
2. **Delete .npy weights after testing** if storage is limited - they can be re-exported
3. **Use `--model gpt2` for quick testing** before larger models
4. **Check available disk space** before exporting large models:
   ```bash
   df -h .
   ```
