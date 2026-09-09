# Bonsai 27B weight-format study

**Date:** 2026-09-08 (the reference Mac, arm64, 64 GB) · **Tool:** `examples/bonsai_weight_study.rs` + `summarize.py` · **Raw results:** `results/*.csv`, `results/SUMMARY.md`

## Question

PrismML's Bonsai 27B ships Qwen3.6-27B in binary (`Bonsai-27B-mlx-1bit`) and ternary
(`Ternary-Bonsai-27B-mlx-2bit`) form. The whitepaper documents the *format* (one FP16
scale per 128 weights, {−1,+1} or {−1,0,+1} codes, applied to embeddings, all projections
and the LM head) but not the *recipe*. This study reverse-engineers what can be read off the
released weights: how the group scale is set, how the codes relate to the pretrained base,
and whether the result is post-training rounding or a trained representation.

## Data

| Artifact | Source | Notes |
|---|---|---|
| 1-bit pack | `prism-ml/Bonsai-27B-mlx-1bit` (5.13 GB) | MLX affine, `group_size=128, bits=1`; 498 quantized language-model matrices |
| Ternary pack | `prism-ml/Ternary-Bonsai-27B-mlx-2bit` (8.49 GB) | MLX affine, `group_size=128, bits=2`; codes use {0,1,2} only |
| Base | `Qwen/Qwen3.6-27B` shards 1,4,6,7,8 (19.7 GB) | bf16; covers layers 0, 1, 3, `embed_tokens`, `lm_head` |

Full-pack statistics cover all 64 layers. Base comparisons cover layers 0 and 1 (Gated
DeltaNet linear attention), layer 3 (first full-attention layer), the embedding and the LM
head, i.e. 25 matrices, 3.7 B weights.

## Method

For every quantized matrix the tool decodes the MLX packing (`w = scale·q + bias`) and
derives the per-group magnitude `s_g` from the code alphabet actually used. Per group of
128 base weights it computes absmean, RMS and the least-squares scale for the shipped codes
(`s_ls = ⟨w,t⟩/⟨t,t⟩`). Across weights it measures sign agreement with the base, the naive
BitNet recipe agreement (`sign(w)` for binary; `clamp(round(w/absmean))` for ternary), relative
Frobenius reconstruction error of the base by the Bonsai weights vs. by the naive recipe, and
flip/zero rates binned by `|w|/absmean`.

## Findings

### 1. Packing convention is exactly as documented

Every group in both packs is symmetric about zero: binary `scale = 2·s_g, bias = −s_g`,
ternary `scale = s_g, bias = −s_g` with code 1 = 0 and code 3 never used (0 of 27.3 B codes).
Binary codes split 49.9 / 50.1 %; ternary codes are 29.7 % zero in every tensor kind and at
every depth (range 27.6–31.2 %).

### 2. The group scale is the group absmean, in both formats

| pack | median `s_g / absmean(base)` | IQR | median `s_g / s_ls` |
|---|---|---|---|
| 1-bit, embed_tokens | 1.000 | 0.034 | 1.000 |
| 1-bit, layer projections | 0.98–1.03 | 0.13–0.23 (in_proj_b 0.50) | 1.01–1.12 (in_proj_b 1.26) |
| ternary, embed_tokens | 1.011 | 0.039 | 0.760 |
| ternary, layer projections | 1.04–1.07 | 0.04–0.05 (in_proj_a/b 0.17/0.28) | 0.78–0.89 |

For the binary format the shipped scale is the least-squares optimum for the base and equals
the base absmean. For ternary it is also the absmean (≈5 % above it after training), and
deliberately **not** the least-squares scale: given ~30 % zeros the LS optimum is the mean
|w| of the surviving weights, ≈1.3× absmean. Both packs therefore share one scale statistic;
the ternary `s_mean` per tensor kind matches the binary one to within a few percent. This is
the BitNet b1.58 absmean recipe with group size 128 instead of per-tensor.

### 3. Codes are the base signs for large weights, and the ternary zero threshold is 0.5·absmean

Sign agreement with the base among weights with |w| ≥ absmean is 99.9–100 % for every
tensor kind except `in_proj_b` (93–97 %). Flip and zero rates by base magnitude (layers
0/1/3 pooled):

| base |w|/absmean | share | 1-bit sign-flip rate | ternary sign-flip rate | ternary zero rate |
|---|---|---|---|---|---|
| < 0.25 | 0.158 | 0.372 | 0.257 | 0.840 |
| 0.25–0.5 | 0.152 | 0.174 | 0.049 | 0.682 |
| 0.5–0.75 | 0.141 | 0.059 | 0.008 | 0.309 |
| 0.75–1 | 0.125 | 0.015 | 0.002 | 0.080 |
| 1–1.5 | 0.194 | 0.001 | 0.000 | 0.006 |
| ≥ 1.5 | 0.230 | 0.000 | 0.000 | 0.000 |

On the embedding and LM head the picture is sharp: ternary zero rate is 96–97 % below
0.5·absmean and 0.2 % above it; 1-bit flips are 4.7 % in the lowest bin and zero elsewhere.
That is `round(w / absmean)` clipped to {−1,0,+1}, i.e. the b1.58 rounding rule. The layer
tensors show the same rule blurred by training.

### 4. The layers were trained after quantization, not rounded

| pack | tensor class | sign agree vs base | naive-recipe agree | rel. err of base: Bonsai | rel. err: naive recipe |
|---|---|---|---|---|---|
| 1-bit | embed_tokens | 0.9965 | 0.9965 | 0.603 | 0.601 |
| 1-bit | lm_head | 0.9886 | 0.9886 | 0.613 | 0.608 |
| 1-bit | layer 0 (8 matrices) | 0.868 | 0.868 | 0.698 | 0.605 |
| 1-bit | layers 1, 3 | 0.912 | 0.912 | 0.652 | 0.607 |
| ternary | embed_tokens | 0.9999 | 0.9991 | 0.508 | 0.512 |
| ternary | layer 0 | 0.951 | ≈0.84 | 0.579 | 0.516 |
| ternary | layers 1, 3 | 0.990 | 0.87–0.97 | 0.532 | 0.519 |

If Bonsai were a post-training rounding of Qwen3.6-27B its codes would equal the naive recipe
and reconstruct the base at least as well as it. Instead 9–13 % of binary signs in the layer
projections differ from the base sign (all among small weights), and the Bonsai weights
reconstruct the base *worse* than naive rounding (0.65–0.70 vs 0.60). The embedding and LM
head are essentially untouched by training. Layer 0 moved the most; the ternary model moved
far less than the binary one (sign agreement 0.99 vs 0.91), consistent with the wider alphabet
needing less compensation. The Gated DeltaNet decay/beta projections `in_proj_a`/`in_proj_b`
(48×5120, still quantized to 1 bit) drifted most of all (binary sign agreement 0.87 / 0.81).

Consistent reading: quantization-aware fine-tuning from the pretrained base with a
straight-through estimator over absmean-g128 binarization/ternarization, in which large
weights keep their sign and small weights are the free variables. Correlation of `s_g` with
the base absmean is 0.43–0.54 for the binary MLP projections versus 0.95–1.0 elsewhere, so
the MLP magnitudes were re-shaped the most.

### 5. Scale structure: closer to per-output-channel than per-input-group

Fraction of scale variance explained by the output row (full packs, all layers):

| tensor kind | 1-bit | ternary |
|---|---|---|
| embed_tokens | 0.78 | 0.87 |
| q/k/v_proj, in_proj_a/b | 0.60–0.74 | 0.80–0.85 |
| in_proj_qkv/z, lm_head | 0.46–0.58 | 0.61–0.77 |
| o_proj, out_proj | 0.30–0.35 | 0.42–0.43 |
| gate/up/down_proj | 0.17–0.28 | 0.37–0.59 |

Scale CV is 0.17–0.26 (binary) and 0.08–0.20 (ternary). For attention and embeddings most
of the scale information is per output channel, the regime this repository's per-channel
vector-alpha work targets; for the MLP it is spread within rows, so group-wise scales carry
information a per-channel scale would lose. Scale statistics are flat across depth
(`s_mean` 0.010–0.011 in every 8-layer bucket).

## Caveats

- Base comparisons use the pretrained Qwen3.6-27B, not Bonsai's unknown fine-tuning starting
  point (an instruct/thinking variant may have been used). Drift attributed to QAT may partly
  be that.
- Only layers 0, 1, 3 were compared against the base; the full-pack statistics cover all 64.
- `naive_agree` for ternary uses the exact-threshold recipe; a learned or slightly different
  threshold would change that column but not the zero-rate table.

## Implications for the Rust engine

- One kernel primitive covers both packs: per-group `s_g` times a {−1,0,+1} dot product;
  the MLX bias is redundant and can be dropped on load (binary `s_g = scale/2`, ternary
  `s_g = scale`).
- Nothing in the language model needs an escape hatch: every matrix incl. `in_proj_a/b`,
  embeddings and LM head is g128 low-bit; only norms, `A_log`, `dt_bias` and `conv1d` are
  full precision.
- The existing `ternary.rs` bitplane kernels apply directly once extended to per-group
  scales; the binary case is the ternary case with no zero plane.

## Reproduce

```bash
cargo run --release --example bonsai_weight_study -- experiments/bonsai/Bonsai-27B-mlx-1bit --all --csv results/bonsai_1bit_all.csv
cargo run --release --example bonsai_weight_study -- experiments/bonsai/Bonsai-27B-mlx-1bit \
    --base experiments/bonsai/Qwen3.6-27B --layers 0,1,3 --csv results/bonsai_1bit_vs_base.csv
python3 summarize.py results/bonsai_1bit_vs_base.csv
```
Full-pack runs take ~5 min (1-bit) / ~8 min (ternary); base comparisons ~4 min each.
