# Third-party notices

This repository contains **no model weights**. Some experiments download or
read weights and tokenizers from their original publishers. Those assets are
governed by their own licenses, which you must review and follow. The licenses
below are as understood when this file was written; confirm on each model card.

| Model | Used by | License (verify on model card) |
|---|---|---|
| GPT-2 | `experiments/03_real_gpt2`, `06_model_evaluation` | MIT |
| TinyLlama 1.1B | `experiments/05_llama2` | Apache-2.0 |
| SmolLM3 | `experiments/06_model_evaluation`, `tests/smollm3_e2e.rs` | Apache-2.0 |
| BitNet b1.58 2B4T | `src/bitnet.rs`, `examples/bitnet_*.rs` | MIT |
| Gemma 4 | `src/gemma4.rs`, `examples/gemma4_*.rs` | Gemma terms of use |
| Bonsai 1 / 2 (PrismML) | `src/bonsai/`, `experiments/08_bonsai_weight_study` | See the PrismML model card |

Small derived artifacts are committed for reproducibility (for example
per-channel calibration tables computed from GPT-2). Rust dependencies are
listed in `Cargo.lock`, each under its own license.
