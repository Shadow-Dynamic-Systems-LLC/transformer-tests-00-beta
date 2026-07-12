# Real GPT-2 Network Testing

> **Historical result withdrawn (2026-07-12).** The 97.1% and α≈0 claims below
> came from a biased objective. Under the corrected own-max output-weight
> formulation, α=1 is analytically direct per-channel weight quantization and
> the coordinate vector adds no advantage over that ceiling. See
> `../../results/alpha-rerun-20260711.md`.

## Overview
Tests vector alpha on real production GPT-2 Small weights from HuggingFace.

## Files
- `real_network_alpha.rs` - Realistic weight testing (Rust)
- `download_gpt2_weights.py` - Downloads GPT-2 from HuggingFace
- `test_gpt2_vector_alpha.py` - Tests vector alpha on real weights
- `gpt2_*.npy` - Real GPT-2 weight matrices (~50MB)
- `gpt2_*_vector_alpha.csv` - Per-channel results
- `gpt2_vector_alpha_results.csv` - Summary results

## Key Results
- **97.1% average improvement** across 6 GPT-2 layers!
- 14,592 channels tested
- Pattern confirmed: All α≈0 for A/B >> 1

This validates the hypothesis on production weights!
