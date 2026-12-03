# CLAUDE.md

> **Alpha-results correction (2026-07-12):** The historical 57–97%, 97.1%,
> and α=0 claims in this file are withdrawn. The corrected output-weight
> formulation is an α=1/per-channel-weight-quantization control; a held-out
> contracted-channel pilot overfit at full width. Use
> `results/alpha-rerun-20260711.md` and
> `experiments/01c_contracted_alpha/results/REPORT.md` as the current record.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## IMPORTANT: Use UV as the Package Manager

**Always use `uv` for Python package management in this project.**

```bash
# Use UV - NOT pip, NOT conda, NOT poetry
uv venv .venv
source .venv/bin/activate
uv pip install transformers torch numpy
```

UV is faster and more reliable than pip. **Do not use pip directly.**

---

## Project Overview

This is the SDS (Shadow Dynamic Systems) Quantization project - a Rust implementation of low-bit quantization for transformer models with comprehensive mathematical verification. The project implements SQ-Split and SQ-Unified scaling laws with proven 57-97% improvement through **vector alpha** (per-channel scaling parameters) over scalar alpha approaches.

## Development Commands

### Building and Testing

```bash
# Build the project
cargo build --release

# Run all tests (44 unit + 14 integration + 17 property tests)
cargo test

# Run specific test suites
cargo test --lib                    # Unit tests only
cargo test --test integration_tests # Integration tests
cargo test --test property_tests    # Property-based tests

# Run tests with output
cargo test -- --nocapture

# Run linting and formatting
cargo clippy
cargo fmt --check

# Build documentation
cargo doc --open
```

### Running Examples

```bash
# Compare SQ-Split vs SQ-Unified
cargo run --release

# Deep comparison analysis
cargo run --example compare --release

# Export baseline metrics to CSV
cargo run --example export_csv --release
```

### Python Experiments

**REMINDER: Use UV as the package manager for all Python work.**

The project includes Python scripts for testing on real transformer models:

```bash
# GPT-2 testing (97.1% improvement on 14,592 channels)
cd experiments/03_real_gpt2
uv venv .venv && source .venv/bin/activate
uv pip install transformers torch numpy pandas  # Use UV, not pip!
python download_gpt2_weights.py
python test_gpt2_vector_alpha.py

# TinyLlama testing
cd experiments/05_llama2
uv venv .venv && source .venv/bin/activate
uv pip install transformers torch numpy
python download_tinyllama_weights.py
python test_tinyllama_vector_alpha.py

# Model evaluation suite
cd experiments/06_model_evaluation
uv venv .venv && source .venv/bin/activate
uv pip install transformers torch numpy
python run_all.py  # Run all model evaluations
```

## Architecture

### Core Mathematical Components

**Scaling Laws** (`src/scaling.rs`):
- `sq_split(a, b, alpha)`: SQ-Split scaling law: `s = A^α / B^(1-α)` (SDS-QNT §6.1)
- `sq_unified(a, b, alpha)`: SQ-Unified scaling law: `s = (A/B)^α` (SDS-QNT §6.2)
- Vector alpha support: per-channel α values for optimal quantization
- Alpha is typically a vector `[out_features]` rather than a scalar

**Quantization** (`src/quantization.rs`):
- `uniform_symmetric_quantize()`: k-bit uniform symmetric quantization (SDS-QNT §5.1)
- Formula: `Q_max = 2^(k-1) - 1`, `S(Z) = max|Z| / Q_max`
- Returns `QuantizationResult` with quantized values, scales, and metrics

**Calibration System** (`src/calibration.rs`):
- `calibrate_projection()`: Optimize per-channel alpha values
- `CalibrationStrategy`: Fast (pattern-based), Hybrid (pattern + outlier search), Accurate (full grid)
- Pattern discovery: α depends on A/B ratio (A/B >> 1 → α ≈ 0, A/B < 0.5 → α ≈ 0.17)
- `ProjectionCalibration`: Stores optimized alpha per layer/projection with metadata
- QTC format: Quantized Transformer Container for caching calibration results

**Neural Network Layers** (`src/layers.rs`):
- `QuantizedLinear`: Linear layer with per-channel vector alpha quantization
- Supports 8-bit quantization with SQ-Unified scaling
- Weight shape: `[in_features, out_features]`
- Alpha shape: `[out_features]` - one α per output channel
- Forward pass: `Y = XW` with quantized weights and activations

### Key Architectural Principles

1. **Vector Alpha is Critical**: Use per-channel alpha (`Array1<f32>`) not scalar alpha (`f32`)
   - Provides 57-97% improvement over scalar approaches
   - Discovered pattern: α depends on per-channel A/B ratio
   - Real GPT-2 validation: 99.97% of channels optimized to α=0 (A/B >> 1)

2. **SQ-Unified vs SQ-Split**:
   - SQ-Unified: 80x more robust to α choice, recommended for production
   - SQ-Split: 20x better quality at optimal α, but sensitive to α selection
   - Use SQ-Unified unless you have strong per-channel calibration

3. **Channel Dimension Convention**:
   - Weights: `[in_features, out_features]`
   - Activations: `[batch, in_features]`
   - Alpha: `[out_features]` - one value per output channel
   - Per-channel statistics computed along output dimension (axis=0 for weights)

4. **Quantization Flow**:
   ```rust
   // 1. Compute channel statistics
   let stats = compute_channel_statistics(&activations, &weights);

   // 2. Calibrate per-channel alpha
   let calibration = calibrate_projection(&activations, &weights, bits, strategy);

   // 3. Apply scaling
   let scales = sq_unified(&stats.a_max, &stats.b_max, calibration.alpha);

   // 4. Quantize
   let result = uniform_symmetric_quantize(&data, bits, Some(&scales), epsilon);
   ```

### Test Structure

- **Unit tests** (44): In `src/*.rs` - test individual functions
- **Integration tests** (14): `tests/integration_tests.rs` - end-to-end pipelines
- **Property tests** (17): `tests/property_tests.rs` - mathematical invariants using proptest
- All tests verify against mathematical specifications (SDS-QNT document)

### Experiment Structure

`experiments/` contains research validating the vector alpha hypothesis:

1. **01_vector_alpha**: Initial hypothesis (75.5% improvement, pattern discovery)
2. **02_dimensionality**: Scalar vs vector vs matrix vs tensor (vector optimal)
3. **03_real_gpt2**: Real GPT-2 validation (97.1% improvement on 14,592 channels)
4. **04_diagnostics**: Fine-grained analysis (α=0 true optimum validation)
5. **05_llama2**: TinyLlama validation

Each experiment directory contains:
- Rust implementation (`.rs` files)
- Python validation scripts (`.py` files)
- Results in CSV format

## Key Documentation

**Specifications** (mathematical definitions):
- `SDS-QNT.md`: Quantization & Scaling specification
- `SDS-ATTN.md`: Attention quantization
- `SDS-CAL.md`: Calibration system specification
- `SDS-ARCH.md`: Transformer architecture map
- `SDS-GUIDE.md`: Implementation guide

**Research Results**:
- `docs/FINAL_ALPHA_REPORT.md`: Complete vector alpha investigation
- `docs/ALPHA_HYPOTHESIS_SUMMARY.md`: Executive summary
- `docs/VECTOR_ALPHA_HYPOTHESIS_RESULTS.md`: Detailed experimental results
- `docs/COMPARISON_GUIDE.md`: SQ-Split vs SQ-Unified trade-offs

## Important Patterns

### Working with Alpha

```rust
// CORRECT: Vector alpha (per-channel)
let alpha = Array1::from_vec(vec![0.0, 0.17, 0.0, 0.56, 0.0]); // [out_features]
let scales = sq_unified(&a_max, &b_max, &alpha);

// AVOID: Scalar alpha (deprecated for production)
let alpha = 0.5; // Single value for all channels - 97% worse than vector!
```

### Pattern-Based Alpha Selection

From experiments on real GPT-2 weights:

```rust
// Discovered pattern (99.97% accuracy on GPT-2):
fn select_alpha_from_ratio(ab_ratio: f32) -> f32 {
    if ab_ratio >= 1.0 {
        0.0  // High A/B: prioritize activation scaling
    } else if ab_ratio >= 0.5 {
        0.56 // Medium A/B: balanced
    } else {
        0.17 // Low A/B: prioritize weight scaling
    }
}
```

### Per-Channel Statistics

```rust
// Compute per-channel maxima for output channels
let a_max = activations.map_axis(Axis(0), |col| {
    col.iter().map(|x| x.abs()).fold(0.0, f32::max)
}); // Shape: [out_features]

let b_max = weights.map_axis(Axis(0), |col| {
    col.iter().map(|x| x.abs()).fold(0.0, f32::max)
}); // Shape: [out_features]
```

### Error Bounds

All quantization must satisfy:
- Quantized values: `|q| ≤ Q_max = 2^(k-1) - 1`
- Reconstruction error: `|Z - Ẑ| ≤ S(Z) / 2`
- Product preservation: `(X/s)(W·s) = XW`

## Common Gotchas

1. **Alpha dimensionality**: Always use vector alpha for real models, not scalar alpha
2. **Channel axis**: Output channels are axis=0 for weight matrices, axis=1 for activations
3. **A/B ratio**: Compute per-channel, not global - the pattern is per-channel dependent
4. **Epsilon handling**: Use `epsilon=1e-8` to prevent division by zero in scaling
5. **Test regression files**: `property_tests.proptest-regressions` is version controlled
6. **Python environment**: Experiments require separate venv with transformers/torch

## Performance Notes

- Use `--release` for accurate benchmarks (100x+ speedup over debug builds)
- Property tests use proptest's shrinking - may take longer on failures
- Real GPT-2 weights: ~14,592 channels per layer, cache results in QTC format
- Vector alpha calibration: Fast mode ~1ms/channel, Accurate mode ~10ms/channel

## Pre-commit Checklist

Before committing code changes:

```bash
cargo test              # All tests must pass
cargo clippy            # No warnings
cargo fmt --check       # Formatting correct
```

For Python experiments (**use UV for package management**):

```bash
# Setup with UV (not pip!)
uv venv .venv && source .venv/bin/activate
uv pip install pytest black mypy

# Run checks
python -m pytest        # If tests exist
python -m black .       # Format Python code
python -m mypy .        # Type checking
```
