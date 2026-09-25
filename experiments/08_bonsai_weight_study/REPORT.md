# Bonsai 27B weight-format study

**Date:** 2026-09-08 (the reference Mac, arm64, 64 GB) · **Tool:** `examples/bonsai_weight_study.rs` + `summarize.py` · **Raw results:** `results/*.csv`, `results/SUMMARY.md`

**Update (2026-09-24):** PrismML shipped Bonsai 2 27B on 2026-09-17 (stronger base,
ternary-only, blockwise Hadamard-rotated packing). See "Bonsai 2 27B (2026-09-17)" at
the end of this report; findings 1–8 and the appendix below describe Bonsai 1 only.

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
| Base | `Qwen/Qwen3.6-27B` shards 1,4,6,7,8,12,13,15 (28 GB) | bf16; covers layers 0, 1, 3, 32, 63, `embed_tokens`, `lm_head` |

Full-pack statistics and the 1-bit-vs-ternary code comparison cover all 64 layers. Base
comparisons cover layers 0, 1, 32 (Gated DeltaNet linear attention), 3 and 63 (full
attention), the embedding and the LM head: 40 matrices, 5.2 B weights.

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

### 5. Drift is flat across depth, with layer 0 and the last layer standing out

Sign agreement with the base and reconstruction error by layer (8 matrices each; layer 3
and 63 have 7):

| layer | type | 1-bit sign agree | 1-bit rel. err (Bonsai / naive) | ternary sign agree | ternary rel. err (Bonsai / naive) |
|---|---|---|---|---|---|
| 0 | DeltaNet | 0.868 | 0.698 / 0.605 | 0.951 | 0.579 / 0.516 |
| 1 | DeltaNet | 0.912 | 0.652 / 0.608 | 0.990 | 0.532 / 0.521 |
| 3 | full attn | 0.913 | 0.651 / 0.606 | 0.990 | 0.532 / 0.518 |
| 32 | DeltaNet | 0.866 | 0.695 / 0.620 | 0.974 | 0.564 / 0.534 |
| 63 | full attn | 0.906 | 0.670 / 0.628 | 0.990 | 0.554 / 0.544 |

There is no monotone depth trend; the middle of the stack moved about as much as layer 0.
Within every layer the drift ranking is the same: `in_proj_b` > `in_proj_a` > MLP > attention
projections > embeddings. The naive-recipe error itself rises slightly with depth (0.605 →
0.628), i.e. deeper base weights are a little less binarisation-friendly.

### 6. The 1-bit and ternary models were trained separately from the same recipe

Comparing codes of the same matrix across the two packs, over all 64 layers:

| quantity | value |
|---|---|
| sign agreement where the ternary code is non-zero | 0.975–0.982 per depth bucket; 0.91 (`in_proj_b`) to 1.000 (embedding) per kind |
| sign of the binary code where the ternary code is zero | 49.7–49.9 % positive (coin flip) |
| correlation of group scales | 0.69–0.76 by depth; 0.53–0.59 for MLP, 0.93–0.95 for `in_proj_a`/embedding |
| median `s_binary / s_ternary` | 0.92–0.96 |

If the ternary model were derived from the binary one (or vice versa) the residual 2–3 %
sign disagreement would not concentrate in the same small-weight population and the scale
correlation would be near 1. Instead the two packs look like independent QAT runs from the
same base with the same absmean-g128 rule: they agree wherever the base sign is decisive
and disagree, at coin-flip rates, exactly where the ternary model chose zero. The binary
scale is 4–8 % smaller than the ternary one, consistent with training shrinking magnitudes
when every weight must carry a sign.

### 7. Scale granularity: g128 beats per-channel by very little on the base

Reconstruction error of the base by the naive recipe under three scale granularities
(mean over analysed layers):

| tensor kind | 1-bit g128 | 1-bit per-row | 1-bit per-tensor | ternary g128 | ternary per-row | ternary per-tensor |
|---|---|---|---|---|---|---|
| embed_tokens | 0.601 | 0.604 | 0.619 | 0.512 | 0.515 | 0.530 |
| q_proj | 0.609 | 0.611 | 0.627 | 0.521 | 0.524 | 0.543 |
| o_proj | 0.624 | 0.633 | 0.642 | 0.539 | 0.549 | 0.561 |
| out_proj (DeltaNet) | 0.611 | 0.624 | 0.641 | 0.524 | 0.537 | 0.561 |
| gate/up/down_proj | 0.604–0.608 | 0.606–0.611 | 0.609–0.616 | 0.515–0.521 | 0.517–0.523 | 0.520–0.529 |

Per-output-channel absmean loses only 0.2–1.3 points of relative error against g128, and
per-tensor loses 0.5–2.5 points. That is the static picture on the base weights only; the
value of the 128-group scale in Bonsai is that training can move each group's magnitude
independently (section 4 shows the MLP scales moved most, with base correlation 0.5–0.6).
For this repository's vector-alpha work the relevant number is the per-row column: a
per-channel scale recovers almost all of the g128 reconstruction quality before training,
and would need training or calibration to make up the rest.

### 8. Scale structure: closer to per-output-channel than per-input-group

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

- Base comparisons use the released `Qwen/Qwen3.6-27B` checkpoint, which PrismML names as
  the base. If their fine-tuning started from a further-tuned variant, part of the drift in
  section 4 would be that rather than QAT. The cross-pack result (section 6) does not depend
  on the base at all.
- Only layers 0, 1, 3, 32, 63 were compared against the base; full-pack and cross-pack
  statistics cover all 64.
- Reconstruction error of the base is a proxy: Bonsai's objective was model behaviour, not
  weight reconstruction, so "worse than naive" is evidence of training, not of a worse
  quantizer.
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
    --base experiments/bonsai/Qwen3.6-27B --other experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit \
    --layers 0,1,3,32,63 --csv results/bonsai_1bit_vs_base.csv
cargo run --release --example bonsai_weight_study -- experiments/bonsai/Bonsai-27B-mlx-1bit \
    --other experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit --all --csv results/bonsai_cross_all.csv
python3 summarize.py results/bonsai_1bit_vs_base.csv
```
Full-pack runs take ~5 min (1-bit) / ~8 min (ternary); base comparisons ~4 min each;
the all-layer cross-pack pass ~15 min.

## Appendix: the model's own account, checked against its weights

The user interrogated Bonsai 27B (1-bit, thinking off) about how it was quantized. Its
answer is generic textbook material; here is each claim against the evidence above.

| Bonsai's claim | Evidence in the weights |
|---|---|
| "each weight is represented by its sign and a separate magnitude … shared across all weights with the same sign" | Wrong. One FP16 magnitude per 128 consecutive weights, shared by both signs (section 1). |
| "weights are divided into groups (e.g., 128 or 256 weights per group). Each group has its own scale factor" | Correct: g128, one scale per group. |
| "Activations are also quantized to 1-bit" | Not in the shipped model or runtimes. Activations are FP16/BF16 in MLX and the GGUF kernels; only weights are binary. |
| "Some layers or components may be kept in higher precision (e.g., 8-bit)" | Wrong for the language model: every matrix incl. embeddings, LM head and the 48×5120 DeltaNet projections is 1-bit g128. Only norms, `A_log`, `dt_bias`, `conv1d` are FP16 (a few MB). The vision tower is 4-bit. |
| "Quantization-Aware Training (QAT) … training the model with simulated quantization errors" | Consistent with section 4: large weights keep the base sign, small weights were re-decided, reconstruction of the base is worse than naive rounding. |
| "Post-Training Quantization (PTQ) … without retraining" | Not what was done: PTQ would reproduce the naive-recipe codes exactly; 9–13 % of layer-projection signs differ. |
| "1-bit quantization can be applied to the trinary weights" (re the user's ternary transformer) | Backwards as stated, but the underlying point holds: both Bonsai packs use the same absmean-g128 rule and the same training recipe; the ternary model is the binary alphabet plus a zero code at `|w| < 0.5·absmean` (section 3), trained independently (section 6). |

The model's throughput line in that session (≈20 tok/s, TTFT 0.5–2.1 s) is a useful
datapoint for the runtime comparison below, but nothing in its answer should be treated
as a description of PrismML's procedure.

## Runtime reference points (this Mac, the reference Mac, 64 GB M-series)

| runtime | pack | decode tok/s | prompt tok/s | peak memory |
|---|---|---|---|---|
| mlx-lm 0.31.3 (stock, Metal) | ternary 2-bit | 32.9 | 8.6 (15-token prompt) | 7.85 GB |
| mlx-lm (stock) | 1-bit | refuses: `bits 1 is not supported` (needs the PrismML MLX fork) | | |
| PrismML app (user's session) | 1-bit | ≈20 | | |
| Rust `bonsai.rs` (scalar bit loops, all cores, f32) | ternary 2-bit | 1.0 | 1.3 (5-token prompt) | ~8 GB packed weights |

The Rust engine is 33× slower than MLX at decode. That gap is the expected cost of a
scalar `trailing_zeros` bit loop against Metal kernels streaming the same ~7 GB of weights;
it is the baseline the NEON kernel work will be measured against. Load time is 194 s
because the packer materialises full `u8` code arrays before building bit-planes.

## Rust engine parity (2026-09-09)

`src/bonsai.rs` runs the packed model end to end (Gated DeltaNet, gated GQA attention with
partial RoPE, SwiGLU, untied LM head) with stateful decode. Against an mlx-lm float32
reference (`experiments/08_bonsai_weight_study/dump_oracle.py`) on a 5-token prompt:

| stage | rel. Frobenius error | note |
|---|---|---|
| embedding | 0 | bit-exact |
| every decoder layer 0–63 | 0.8–1.5 × 10⁻⁵ | float-summation noise |
| final norm / logits | 1.1 × 10⁻⁵ / 5.3 × 10⁻⁶ | top-5 identical: `[283, 198, 11, 8, 271]` |

Two conventions had to be taken from the MLX runtime rather than the HF reference:
the DeltaNet q/k l2-norm adds its 1e-6 epsilon to the *mean* of squares
(`rms_norm(x)/sqrt(dk)`), not the sum, which matters at the first token where the conv
output is tiny; and the oracle dump has to pass a causal mask to full-attention layers when
calling them directly (an un-masked dump silently produces non-causal references).
`examples/bonsai_probe.rs --trace` compares every layer-0 intermediate against
`experiments/08_bonsai_weight_study/trace_layer0.py` for future regressions.

### Reproduce the engine check

```bash
cd experiments/bonsai && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-lm transformers torch numpy safetensors
.venv/bin/python ../08_bonsai_weight_study/dump_oracle.py Ternary-Bonsai-27B-mlx-2bit oracle_f32 785,6722,315,9622,374 --f32
.venv/bin/python ../08_bonsai_weight_study/trace_layer0.py Ternary-Bonsai-27B-mlx-2bit oracle_f32 785,6722,315,9622,374
cd ../.. && cargo run --release --example bonsai_probe -- experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 16
```

## Bonsai 2 27B (2026-09-17)

PrismML released Bonsai 2 27B on 2026-09-17, ten days after this study, on a stronger
base: `Qwen/Qwen3.8-27B` (Bonsai 1 was Qwen3.6-27B). Ternary only — no 1-bit variant as
of 2026-09-24. Apache 2.0. Facts below verified 2026-09-24 against the released pack;
local copy at `experiments/bonsai/Ternary-Bonsai-2-27B-mlx-2bit`.

**Packs.** `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`: 8.6 GB, 2390 tensors, split into a
7.67 GB language model and a 0.92 GB FP16 vision tower (333 `vision_tower.*` tensors).
`prism-ml/Ternary-Bonsai-2-27B-gguf`: PTQ1_0 (5.95 GB, dense trits), PQ2_0 (7.21 GB,
2-bit slots), F16 (53.8 GB).

**Quality.** PrismML's numbers, 14 thinking-mode benchmarks, EvalScope+vLLM on H100:

| model | avg score | bits/weight | size |
|---|---|---|---|
| Qwen3.8-27B FP16 | 86.32 | 16 | — |
| UD-Q4_K_XL | 85.18 | 5.2 | 17.6 GB |
| Bonsai 2 (ternary) | 84.78 | 1.72 (true) | 8.6 GB |
| IQ2_XXS | 72.59 | 2.8 | 9.4 GB |
| Bonsai 1 (same 14 benchmarks, Qwen3.6 base) | 80.98 | — | — |

Bonsai 2 = 98.2 % of its FP16 base at 1.72 true bits/weight. Per-category, Bonsai 2 vs.
its FP16 base: math 96.57 vs. 97.06, coding 89.42 vs. 89.07, IFEval 91.31 vs. 91.50,
MMLU-Redux 89.09 vs. 91.46, MuSR 70.63 vs. 79.63, vision 66.19 vs. 71.36.

**Architecture unchanged.** Same config as Bonsai 1: 64 layers (48 Gated DeltaNet + 16
full attention), hidden 5120, intermediate 17408, vocab 248320, identical
`language_model.*` tensor names, 2-bit affine group-128 with `bias = −scale`.

**Format change 1: blockwise Hadamard rotation.** Every packed matrix, including
`embed_tokens` and `lm_head`, is now stored in a rotated basis rather than raw weight
space: block size 1024, normalized Sylvester Walsh–Hadamard transform (scale
`1/√1024`), with an explicit ±1 sign vector per module stored as `<name>.signs` (F32,
length = input width). Sign vectors are identical across all modules sharing an input
width (5120, 6144, 17408) — confirmed by hashing all 402 sign tensors in the pack. The
runtime computes `H·(signs ⊙ x)` before each quantized matmul; embedding rows instead
apply the inverse, `signs ⊙ (H·w)`. `config.json` declares `model_type:
prism_hadamard_qwen35`, `schema_version: 2`, a `modules[]` list (path, block size,
embedding flag) and `hadamard_config: hadamard.json`. Loading the pack with an ordinary
MLX loader that skips the rotation produces wrong output silently, not an error. The
rotation is folded into the weights offline, so it costs no extra bits — it changes what
basis the 2-bit codes quantize, not how many of them there are.

**Format change 2: dense GDN control projections.** `linear_attn.in_proj_a` /
`in_proj_b` (`[48, 5120]` each) are stored dense in F32, not packed — Bonsai 1 packed
these. PrismML states this is 26.2 M params (0.0976 % of the language model): the
recurrent-state path of the linear-attention layers, plus norm weights, held at higher
precision.

**Runtime.** The MLX pack loads on stock `mlx` 0.32.0 / `mlx-lm` 0.31.3 / `mlx-vlm`
0.6.3 via a bundled `runtime/` directory — no PrismML fork needed, unlike Bonsai 1's
1-bit pack. Quirk: `runtime/artifact.load_model` rejects the pack (it checks
`schema_version == 1`); `vision_artifact.load_vl_model` works. The GGUF packs still
require PrismML's llama.cpp fork, since the Hadamard transform is not upstream.

**Rust engine.** `src/bonsai.rs` (commit `5124f3b`) loads Bonsai 2. Parity against the
pack's own MLX runtime, f32: embedding bit-exact, all 64 layers ≤ 6 × 10⁻⁵ relative,
logits 2.3 × 10⁻⁵, identical top-5. With int8 activations: logits error 4.4 × 10⁻³
(Bonsai 1 int8 was 1.2 × 10⁻²) — the rotation flattens activation outliers, so per-group
int8 activation quantization loses less on the rotated basis. Decode: 19.2 tok/s vs.
Bonsai 1's 19.8 tok/s, int8, same M5 Pro session. Oracle script:
`experiments/08_bonsai_weight_study/dump_oracle_bonsai2.py`, dumps in
`experiments/bonsai/oracle_bonsai2_f32`.

**Hypothesis (J. Crittenden, unconfirmed).** The author suspects PrismML has a
repeatable, LLM-driven workflow that runs quantization in iterated passes with a
confirming eval after each pass, and that this — not a technical ceiling — is why they
ship one compaction method (ternary, same absmean-g128 pipeline, now plus a folded-in
Hadamard rotation) rather than several: a single method lets them iterate the same
recipe indefinitely instead of re-deriving a new one per method. The jump from Bonsai 1
(95 % of its base) to Bonsai 2 (98.2 % of a stronger base) in about two months is
consistent with that but does not establish it. Evidence that would confirm it: release
cadence (further point releases on a similar timescale), the same pipeline reappearing
across other sizes (1.7B/4B/8B) and the vision/image models, technical detail in a
future whitepaper, and whether PrismML ever publishes the training/eval loop itself.
