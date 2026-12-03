# BLOCKERS.md

Current blockers preventing ternary model inference from working.

---

## CRITICAL: Prior Vector-Alpha Results Invalidated (2026-07-11)

A code review found that every MSE objective used in the vector-alpha
experiments compared a **scaled** quantized product against the **unscaled**
ground truth (or, in later scripts, used per-channel max grids that cancel
the scale exactly). The scaled-vs-unscaled variants make the error term
proportional to |1 − s|, which is minimized at s = 1 — i.e. **α = 0 wins
mechanically, regardless of the data**. This contaminates:

- The "99.97% of channels optimal at α=0" GPT-2 finding (experiments/03)
- The "α=0 is a true optimum" fine-grid conclusion (experiments/04)
- The 57–97% vector-vs-scalar improvement numbers (experiments/01–05)
- `docs/FINAL_ALPHA_REPORT.md` and the preprint's quantitative claims

**Fixed on 2026-07-11** (objectives corrected in `src/calibration.rs`,
`src/layers.rs`, and the Python scripts in experiments/03/04/05/07; the
corrected scheme quantizes activations on their own grid, scaled weights on
one grid shared across output channels, and divides the product back by s).
Nine additional correctness bugs were fixed in the same pass (per-axis
quantization, missing dequantization in `QuantizedLinear::forward`, ternary
bitplane row misalignment for `in_features % 8 != 0`, Gemma4 GQA head
mapping / missing RoPE / sliding-window off-by-one, KV-cache per-token
scale collapse, YaRN placeholder, BitNet decode edge cases).

**Outstanding**: the historical results have been withdrawn or superseded by
the corrected reruns recorded in `results/alpha-rerun-20260711.md` and
`experiments/01c_contracted_alpha/results/REPORT.md`. The standalone Rust
experiment files (`experiments/01_vector_alpha/*.rs`,
`experiments/02_dimensionality/*.rs`) still mix per-in-channel activation
scaling with per-out-channel weight scaling (product not preserved) and need
a design decision, not just a patch. Gemma 4 now has end-to-end text wiring
and working MoE scale use, but the real E2B checkpoint exposed dense-model,
Per-Layer Embedding, attention/RoPE, and checkpoint-validation gaps. See
`docs/GEMMA4_HANDOFF.md` for the tested status and ordered completion plan.

---

## RESOLVED: Pre-trained BitNet B1.58 Inference — Working

**Status**: RESOLVED (2026-04-15)

The `bitnet-b1.58-2B-4T` model now produces correct output in Rust.
`"The capital of France is"` → `" Paris"` (rank 1, logit 18.44 vs reference 18.625).

### Root Cause of Previous Failure

`unpack_u8_ternary` used a local 4-row grouping (`out[4*i + k]`) but the
HuggingFace packing format uses a stride-of-`n_packed_rows` layout:
bit-pair `k` of packed row `i` → logical row `i + k * n_packed_rows`.
This scrambled every weight matrix in the model.

Additional fixes landed in the same session:
- **RoPE**: switched to HuggingFace split rotation (`[-x₂ | x₁]`) from interleaved
- **ActQuant**: per-token INT8 fake quantization added before all 7 linear layers
- **Streaming forward pass**: layers loaded one-at-a-time to stay within 8 GB RAM

---

## Primary Blocker: Ternary PTQ Causes Model Collapse

**Status**: Confirmed via experiments/06_model_evaluation — applies to PTQ only, not QAT-trained models

Post-training ternary quantization (PTQ) produces garbage output regardless of calibration quality.

### Measured Reconstruction Error

| Quantization | Bits | Relative Error | Inference |
|--------------|------|----------------|-----------|
| INT8 | 8 | <1% | Works |
| INT4 | 4 | 1-5% | Mostly works |
| **Ternary** | **~2** | **30-50%** | **Collapse** |

Even with optimal per-channel LSQ scales:
- RMSE / std ratio: **36%** (vs <1% for INT8)
- Per-layer relative error: 20-34%
- Model output: incoherent token sequences

### Root Cause

Ternary quantization `{-1, 0, +1} × scale` is too lossy for models not trained with quantization awareness:
- Only ~2 bits per weight
- ~44% weight sparsity (zeros)
- Information loss compounds across 12+ layers

---

## What We Have (Complete)

| Component | Location | Status |
|-----------|----------|--------|
| Ternary weight encoding | `src/ternary.rs` | Bitplane, 2 bits/weight |
| INT8 activation quantization | `src/layers.rs` | Dynamic per-batch |
| Ternary GEMM kernels | `src/kernels/ternary.rs` | Scalar + LUT-GEMM |
| Full transformer stack | `src/transformer.rs` | Attention, FFN, RoPE, GQA |
| Per-channel calibration | `src/calibration.rs` | QTC format, vector alpha |
| Inference engine | `src/inference.rs` | Autoregressive generation |
| PyO3 Python bindings | `python/` | Weight loading, inference |

**The inference infrastructure works correctly.** The problem is the quantization precision, not the implementation.

---

## What's Missing for BitNet

### Critical: Quantization-Aware Training (QAT)

The `SDS-QAT.md` spec exists but is **not implemented**.

Required components:
- [ ] Straight-Through Estimator (STE) for gradients through discrete weights
- [ ] Learnable scale parameters (currently fixed at calibration)
- [ ] Backward pass through ternary quantization
- [ ] Training loop with quantization noise
- [ ] Loss functions (blockwise, E2E-QP per spec)

### Important: Activation Quantization

Current: INT8 only (8 bits)
BitNet uses: 1-2 bit activations with learnable thresholds

- [ ] Per-token activation quantization
- [ ] Per-channel activation quantization
- [ ] INT4/INT2 activation modes
- [ ] Asymmetric quantization support

### Nice to Have: Performance

- [ ] SIMD kernels (AVX2, ARM NEON)
- [ ] GPU/CUDA support
- [ ] Kernel fusion

---

## Path Forward Options

### ~~Option A: Use Pre-trained BitNet Models~~ — COMPLETE
**Effort**: Low | **Risk**: Low | **Dependency**: External

- ~~Wait for/find BitNet checkpoints trained with QAT~~ Done: `bitnet-b1.58-2B-4T`
- ~~Load into our inference engine~~ Done: streaming safetensors loader in `src/bitnet.rs`
- ~~Test if our ternary forward pass works with properly-trained weights~~ Done: Paris rank 1

**What's left**: Performance (13s/forward-pass, single-threaded f32, no SIMD)

### Option B: PyTorch QAT → Export to Our Format
**Effort**: Medium | **Risk**: Medium | **Dependency**: PyTorch

1. Implement QAT training loop in PyTorch
2. Train/fine-tune model with ternary quantization noise
3. Export final ternary weights to our format
4. Use our Rust inference engine

**Pros**: Leverage PyTorch ecosystem, proven training infrastructure
**Cons**: Two codebases to maintain, export complexity

### Option C: Native Rust QAT Implementation
**Effort**: High | **Risk**: High | **Dependency**: None

1. Implement SDS-QAT spec in Rust
2. Add autograd/backward pass support
3. Integrate with training loop
4. Full native solution

**Pros**: Single codebase, full control
**Cons**: Significant engineering effort, reinventing PyTorch

### Option D: Pivot to INT4 Quantization
**Effort**: Medium | **Risk**: Low | **Dependency**: None

- Abandon ternary for standard INT4 quantization
- 1-5% relative error is acceptable for most models
- Well-understood PTQ techniques exist

**Pros**: Known to work, simpler implementation
**Cons**: Loses ternary's memory/compute benefits

---

### Option E: Ternary Attention Only (FAILED)
**Effort**: Low | **Risk**: High | **Dependency**: None

Keep weights in higher precision (INT8/FP16), but ternarize Q/K or attention scores.

**Experimental Results** (experiments/07_ternary_attention):

Single-token metrics looked promising:
- ~50% top-8 overlap, ~0.78 spearman correlation
- 83-92% single-token prediction match
- Logit cosine ~0.93

**But generation completely breaks:**
```
Baseline:  "The capital of France is the capital of the French Republic..."
Ternary:   "The capital of France is of of of of of of of of of of..."
```

Even selective ternary (skipping sensitive layers) produces the same collapse.

**Why it fails**: Single-token metrics are misleading. Errors compound during autoregressive generation, causing attention to collapse into repetitive patterns.

**Conclusion**: Ternary attention requires QAT, not just selective application.

---

## Recommended Path

**Short term**: Option A - Test with existing BitNet/ternary-trained models
**Medium term**: Option B - PyTorch QAT with export pipeline
**Long term**: Option D - Pivot to INT4 if ternary proves infeasible

**Key Learning**: Standard metrics are deceptive!

```
Under teacher forcing:
  Logit cosine:    0.999  ← Looks perfect
  Top-1 match:     5%     ← Actually broken
```

High cosine similarity does NOT mean correct predictions. The logit vectors can be highly correlated but have completely different argmax. Always test with **top-1 accuracy** and **actual generation**.

---

## References

- `experiments/06_model_evaluation/analyze_reconstruction.py` - Reconstruction error analysis
- `experiments/06_model_evaluation/README.md` - Evaluation findings
- `experiments/07_ternary_attention/` - **Ternary attention experiments (promising!)**
- `SDS-QAT.md` - QAT specification (unimplemented)
- `SDS-QNT.md` §8 - Ternary quantization methods

---

*Last updated: 2026-04-15*
