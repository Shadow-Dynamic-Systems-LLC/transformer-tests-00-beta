# TransformerTests 00β

*(Rust crate: `sds_quantization`; repository: `transformer-tests-00-beta`)*

**Classification: Experimental Research — No Maintenance Commitment.**

Low-bit quantization research for transformer models, in Rust: the SDS
(Shadow Dynamic Systems) scaling laws with mathematical verification, plus a
from-scratch inference engine (CPU and Apple Metal) used to test ternary and
2-bit models end to end.

> **Status: research code.** Nothing here is a stable API. Several earlier
> claims were withdrawn after review (see
> [Vector Alpha Hypothesis](#vector-alpha-hypothesis)); the repository keeps
> the record rather than rewriting it. Issues and corrections are welcome.

## Research contract

- **TransformerTests**: experimental implementations and empirical
  investigations of transformer architectures.
- **00**: the first research series, not a software release version.
- **beta**: implementation continuity, backward compatibility and a complete
  development history are *not* guaranteed.

The durable record is **Test -> Result -> Commit -> Repeat**: experimental
checkpoints and their results, not the intervening engineering process. Earlier
history was deliberately condensed (see the first commit). The one thing kept
is reproducibility without developmental continuity: each recorded result
should be attributable to a specific implementation, configuration and
evaluation procedure. Where that is not true (for example
`experiments/precorrection_apr2026/`), the result is labelled historical.

## What is in here

| Area | Where | State |
|---|---|---|
| SQ-Split / SQ-Unified scaling laws, uniform k-bit quantizer, evaluation harness | `src/scaling.rs`, `src/quantization.rs`, `src/evaluation.rs` | Implemented; unit, integration and property tests |
| Gemma 4 text inference with KV cache | `src/gemma4.rs`, `examples/gemma4_generate.rs` | Runs on CPU; see `docs/GEMMA4_HANDOFF.md` |
| Bonsai 1/2 ternary models (27B) in Rust, CPU int8 and Metal decode | `src/bonsai/`, `examples/bonsai_generate.rs` | Metal decode ~30 tok/s on an M-series Mac; see `docs/BONSAI_HANDOFF.md` |
| BitNet b1.58 loader and probes | `src/bitnet.rs`, `examples/bitnet_*.rs` | Experimental |
| Weight study of released ternary models | `experiments/08_bonsai_weight_study/` | Report with data |
| Vector-alpha experiments (corrected) | `experiments/01*`-`04*`, `results/` | Original claims withdrawn; corrected record in `results/` |

Model weights are **not** included; download them from their original sources
and respect their licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
Examples take a model directory as an argument. The BitNet examples default to
`experiments/bitnet-b1.58-2B-4T`.

## Overview

This project implements the mathematical foundations of low-bit quantization for transformer models, specifically:
- **SQ-Split scaling law** (SDS-QNT Section 6.1): `s^split_j(α) = A_j^α / B_j^(1-α)`
- **SQ-Unified scaling law** (SDS-QNT Section 6.2): `s^unified_j(α) = (A_j / B_j)^α`
- **Uniform symmetric k-bit quantization** (SDS-QNT Section 5.1)
- Evaluation framework for comparing quantization methods

## Mathematical Definitions

### SQ-Split Scaling Law

```text
s^split_j(α) = A_j^α / B_j^(1-α)

where:
  A_j = max|X_{:,j}| (activation channel maximum)
  B_j = max|W_{:,j}| (weight channel maximum)
  α ∈ [0,1]
```

**Properties:**
- Asymmetric with respect to A and B
- Depends on absolute magnitudes
- At α=0: s = 1/B
- At α=1: s = A

### SQ-Unified Scaling Law

```text
s^unified_j(α) = (A_j / B_j)^α

where parameters are the same as SQ-Split
```

**Properties:**
- Symmetric in log-space
- Depends on ratio A/B
- At α=0: s = 1
- At α=1: s = A/B

### Uniform Symmetric Quantization

```text
Q_max = 2^(k-1) - 1
S(Z) = max|Z| / Q_max
Z^(q) = clip(round(Z / S(Z)), -Q_max, Q_max)
Ẑ = Z^(q) · S(Z)
```

## Project Structure

```
src/
├── lib.rs              # Library exports
├── main.rs             # Example program
├── scaling.rs          # Scaling law implementations
├── quantization.rs     # Quantization operators
├── evaluation.rs       # Evaluation framework
└── data_generation.rs  # Synthetic data generation

tests/
├── integration_tests.rs  # End-to-end pipeline tests
└── property_tests.rs     # Property-based mathematical verification

examples/
├── compare.rs          # Deep comparison of scaling methods
└── export_csv.rs       # Export baseline metrics

experiments/
├── 01_vector_alpha/    # Vector alpha hypothesis (original claim withdrawn)
├── 02_dimensionality/  # Scalar vs vector vs matrix vs tensor
├── 03_real_gpt2/       # Real GPT-2 testing (original claim withdrawn)
└── 04_diagnostics/     # Fine-grained validation experiments

docs/
└── *.md                # Complete investigation documentation

results/
└── baseline/           # Baseline quantization metrics
```

## Features

- **Complete mathematical implementation** with exact formulas from specifications
- **300+ unit tests**, integration tests and proptest property tests for mathematical invariants (`cargo test`; tests needing downloaded weights are ignored by default)
- `unsafe` is confined to the SIMD (x86 AVX2), Metal and Bonsai threadpool/GEMV kernels; the scaling-law and quantization core is safe Rust
- **Comprehensive documentation** with mathematical definitions

## Usage

### Basic Example

```rust
use sds_quantization::{
    scaling::{sq_split, sq_unified},
    quantization::uniform_symmetric_quantize,
    data_generation::{generate_channel_batch, GenerationMode},
};
use ndarray::Array1;

// Generate test data
let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));

// Compute per-channel maxima
let a = Array1::from_vec(vec![2.0, 4.0, 8.0]);
let b = Array1::from_vec(vec![1.0, 2.0, 4.0]);

// Apply SQ-Split scaling
let scales = sq_split(&a, &b, 0.5);

// Quantize with 8 bits
let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
```

### Running Tests

```bash
# Run all tests
cargo test

# Run unit tests only
cargo test --lib

# Run integration tests
cargo test --test integration_tests

# Run property tests
cargo test --test property_tests

# Run with output
cargo test -- --nocapture
```

### Running the Example

```bash
cargo run --release
```

This compares SQ-Split and SQ-Unified scaling laws across different α values.

## Test Coverage

### Unit Tests (44 tests)
- **Scaling laws** (14 tests)
  - Mathematical definition verification
  - Boundary conditions (α=0, α=1)
  - Input validation
  - Scaling invariance

- **Quantization** (16 tests)
  - Mathematical formula verification
  - Reconstruction accuracy
  - Clipping behavior
  - Per-axis quantization
  - Error bounds

- **Data generation** (10 tests)
  - Dimension correctness
  - Statistical properties
  - Reproducibility
  - Mode variations

- **Evaluation** (4 tests)
  - Pipeline integration
  - Variant comparison
  - Bit-width effects

### Integration Tests (14 tests)
- Full pipeline execution
- Scaling + quantization + dequantization
- Product preservation
- Multi-bit-width comparison
- Reproducibility
- Edge cases
- SDS-QNT functional correctness (Section 12.1)

### Property-Based Tests (17 tests)
- Boundary value verification (α=0, α=1)
- Scaling preserves XW product
- Quantization bounds (Q_max)
- Error bounds (scale/2)
- Dequantization inversion
- Scale formula (S(Z) = max|Z| / Q_max)
- Symmetry properties
- Monotonicity
- Ratio invariance

## Mathematical Verification

All implementations are verified against their mathematical definitions:

1. **SQ-Split**: Tested that `s = A^α / B^(1-α)` for all α ∈ [0,1]
2. **SQ-Unified**: Tested that `s = (A/B)^α` for all α ∈ [0,1]
3. **Quantization**: Verified `S(Z) = max|Z| / Q_max`
4. **Reconstruction error**: Confirmed error ≤ scale/2
5. **Product invariance**: Verified `(X/s)(W·s) = XW`

## Performance

Example output showing MSE comparison:

```
   Alpha    SQ-Split MSE  SQ-Unified MSE
   0.000       38.391         0.863
   0.500        0.834         0.834
   1.000        0.020         0.837

Best configurations:
  SQ-Split:   α = 1.000, MSE = 0.020
  SQ-Unified: α = 0.875, MSE = 0.826
```

## Dependencies

- `ndarray` (0.16): N-dimensional array operations
- `rand` (0.8): Random number generation
- `rand_distr` (0.4): Statistical distributions
- `approx` (0.5): Floating-point comparisons (dev)
- `proptest` (1.4): Property-based testing (dev)

## Comparison Tools

### Gemma 4 text inference

The Gemma 4 text path loads real embeddings, all transformer/MoE blocks, final
RMSNorm, and the tied language-model head. It supports greedy or seeded
temperature/top-k generation. Per-model generation defaults are loaded from
`generation_config.json` when present. The loader currently expects a single
`model.safetensors` file.

```bash
cargo run --release --example gemma4_generate -- /path/to/gemma4 2,3,4 16
cargo run --release --example gemma4_generate -- /path/to/gemma4 --text "The capital of France is" 16
```

The example accepts token IDs or raw text (`--text`) and will automatically apply
`chat_template.jinja` when present in the model directory before tokenization.
It can also print decoded generated text for the text mode.

Validation checks to confirm inference is live after build:

```bash
# 1) Quick forward + generation smoke tests
cargo run --release --example gemma4_generate -- /path/to/gemma4 2,3,4 2
cargo run --release --example gemma4_generate -- /path/to/gemma4 --text "The capital of France is" 8

# 2) Run checkpoint integration smoke test (ignored by default; run explicitly)
cargo test --test gemma4_generation_tests -- --ignored test_downloaded_gemma4_checkpoint_forward_and_generate

# 3) Run both checkpoint smoke tests (including reference snapshot) with one command
./tools/gemma4_inference_checkpoint_smoke.sh experiments/gemma-4-E2B-it 2,3,4 2
```

Expected:
- process exits successfully
- `initial_top10:` line is printed and contains finite scores
- generated token ids are emitted as a comma-separated list

### Deep Comparison Analysis

```bash
# Run comprehensive comparison
cargo run --example compare --release

# Export data to CSV for analysis
cargo run --example export_csv --release
```

See `docs/COMPARISON_GUIDE.md` for detailed analysis of SQ-Split vs SQ-Unified, including:
- Quality vs robustness trade-offs
- Alpha sensitivity analysis
- Performance benchmarks
- Distribution-specific behavior
- Decision framework for choosing between methods

**Key Finding**: SQ-Split achieves 20x better quality at optimal α, but SQ-Unified is 80x more robust to α choice.

## Vector Alpha Hypothesis

> **Historical result withdrawn (2026-07-12).** The former 57–97% and
> near-universal α=0 claims were produced by contaminated objectives. The
> corrected output-weight experiment reduces analytically to per-channel
> weight quantization at α=1, while the product-preserving contracted-channel
> pilot overfits at the full 768-channel width. See
> `results/alpha-rerun-20260711.md` and
> `experiments/01c_contracted_alpha/results/REPORT.md`.

A major investigation into whether alpha should be a **per-output-channel vector** rather than a global scalar.

### Key Results (corrected)

The original 57-97% improvement and "alpha = 0 is optimal" claims are
**withdrawn**: they came from contaminated objectives. After correction:

- The corrected output-weight experiment reduces analytically to per-channel
  weight quantization (alpha = 1), i.e. it is a control, not a discovery.
- On GPT-2 projections the corrected rerun shows 21-49% RMSE improvement of
  vector over scalar alpha (mean 32.5%) under the shared-weight-grid objective;
  see `results/alpha-rerun-20260711.md` for exactly what is and is not claimed.
- The product-preserving contracted-channel pilot overfits at the full
  768-channel width.

### Experiments (original investigation, historical)

See `experiments/` directory for complete investigation:

1. **Vector Alpha Hypothesis** (01)
2. **Dimensionality Analysis** (02)
3. **Real GPT-2 Testing** (03)
4. **Diagnostic Analysis** (04)

The headline numbers originally attached to these were withdrawn; see above.

### Quick Start

```bash
# Run vector alpha experiment
cargo run --example vector_alpha_hypothesis --release

# Test on GPT-2 weights (requires Python)
cd experiments/03_real_gpt2
uv venv .venv && source .venv/bin/activate
uv pip install transformers torch numpy pandas
python download_gpt2_weights.py
python test_gpt2_vector_alpha.py
```

See `experiments/README.md` and `docs/FINAL_ALPHA_REPORT.md` for complete details.

## SDS Specification Compliance

This implementation follows:
- **SDS-QNT Section 5.1**: Uniform k-bit Quantizer
- **SDS-QNT Section 6.1**: SQ-Split Scaling
- **SDS-QNT Section 6.2**: SQ-Unified Scaling
- **SDS-QNT Section 12.1**: Functional Correctness Criteria

## References

See the project documentation:
- `SDS-QNT.md`: Quantization & Scaling Specification
- `SDS-ATTN.md`: Attention Quantization Specification
- `SDS-ARCH.md`: Transformer Architecture Map
- `SDS-GUIDE.md`: Implementation Guide
- `PSEUDOCODE.md`: Original Python reference implementation

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution
intentionally submitted for inclusion in this work, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions. The implementation is clean-room, based on the
mathematical specifications in the `SDS-*.md` documents.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Tests must pass before merging:

```bash
cargo test && cargo clippy
```
