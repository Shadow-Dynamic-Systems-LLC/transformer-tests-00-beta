# Bonsai 27B in Rust — handoff

Last verified: 2026-09-09 on the reference Mac (`the reference Mac`, Apple arm64, 64 GB).
Branch: `bonsai-weight-study` (stacked on `gemma4-kv-cache-decode`; both unpushed).

## State

- `src/bonsai.rs` runs PrismML's Bonsai 27B (Qwen3.6-27B hybrid: 48 Gated DeltaNet +
  16 gated-GQA attention layers, SwiGLU, untied LM head) directly from the MLX packs.
  Weights stay packed as bit-planes (sign + optional non-zero) with per-group f32 scales.
  Ternary pack ≈ 8 GB resident, binary ≈ 4.3 GB. Stateful prefill/decode (conv + SSM state,
  KV cache).
- Parity vs mlx-lm float32 on the ternary pack: embedding bit-exact, all 64 layers and logits
  ≈1e-5 relative, identical top-5 (`experiments/08_bonsai_weight_study/REPORT.md`,
  "Rust engine parity").
- Speed: **1.0 tok/s decode** (scalar bit loops, all cores) vs **32.9 tok/s** mlx-lm Metal.
  Load 194 s.
- `src/mlx_quant.rs`: MLX affine-quant safetensors decoder. `examples/bonsai_weight_study.rs`
  + `experiments/08_bonsai_weight_study/`: weight-format study (scale = group absmean, b1.58
  rounding, QAT drift; see REPORT.md).

## Files and data (all under the repo)

| path | what |
|---|---|
| `experiments/bonsai/Bonsai-27B-mlx-1bit/` | 1-bit pack (5.1 GB), gitignored |
| `experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit/` | ternary pack (8.5 GB), gitignored — the oracle model |
| `experiments/bonsai/Qwen3.6-27B/` | base shards 1,4,6,7,8,12,13,15 (28 GB), gitignored |
| `experiments/bonsai/oracle_f32/` | mlx-lm float32 reference dumps for tokens `785,6722,315,9622,374` (+ `trace_*` layer-0 intermediates) |
| `experiments/bonsai/.venv/` | uv venv, Python 3.12: mlx 0.32.2, mlx-lm 0.31.3, transformers 5.16.1, torch 2.14 |
| `experiments/08_bonsai_weight_study/dump_oracle.py` | dumps per-layer refs (`--f32` casts the model to float32; passes a causal mask to attention layers) |
| `experiments/08_bonsai_weight_study/trace_layer0.py` | dumps layer-0 intermediates |
| `examples/bonsai_probe.rs` | `PACK ORACLE [n_layers] [--decode N] [--trace]` parity + timing |

Stock mlx-lm runs the ternary pack but refuses the 1-bit pack (`bits 1 not supported`; needs the
PrismML MLX fork). The Rust path is alphabet-agnostic, so the 1-bit pack runs unverified.

## Conventions that bit us (keep)

- MLX packs store RMSNorm weights already `+1` (HF Qwen3.5 uses `1 + w`): plain `x_norm * w`.
  The GDN gated norm is *not* offset. Gate order: norm, then `* silu(z)`.
- DeltaNet q/k l2-norm: mlx-lm does `rms_norm(x, eps=1e-6)/sqrt(dk)`, i.e. eps on the *mean*
  of squares (HF adds it to the sum). Measurable at token 0. We follow MLX.
- `q_proj` emits `[q | gate]` per head; output `* sigmoid(gate)` before `o_proj`.
- RoPE: first 64 of 256 dims, rotate-half pairing, theta 1e7; text-only mRoPE = plain RoPE.
- Dumping mlx-lm layers directly needs `create_attention_mask(h, None)` for attention layers,
  `None` for GDN layers — otherwise references are non-causal.
- Binary MLX packing: `scale = 2 s_g, bias = -s_g`; ternary: `scale = s_g, bias = -s_g`,
  codes {0,1,2} (code 3 unused). `QuantLinear::from_mlx` derives `s_g` from the max code present.
- Repo is not rustfmt-clean: use `rustfmt <file>`, never bare `cargo fmt`.

## Next: NEON binary/ternary GEMV

Current inner loop (`QuantLinear::matmul`): per output row, per 128-group (2 × u64 words),
`pos = sign & nz`, `neg = !sign & nz`, iterate set bits with `trailing_zeros`, accumulate f32,
multiply by the group scale. Rows are split across `available_parallelism()` threads.

Plan, in order:

1. **Exact-f32 NEON path first** (keeps parity bit-for-bit in spirit, no activation
   quantization): per 4 lanes load `float32x4_t x`, expand 4 bits of `sign` into a
   `uint32x4_t` mask of `0x80000000` and `veor` to negate, expand 4 bits of `nz` into an
   all-ones/zero mask and `vand` to zero, `vaddq_f32` into 4 accumulators; horizontal add
   once per group, FMA the scale. Bit expansion via `vtst`/`vshl` against constant lane
   masks, or an 8-bit → 8-lane table (`vqtbl1q`). Target: bandwidth-bound. Ternary weight
   traffic is ~6.8 GB planes + 0.85 GB scales per token, so ~20 tok/s is the ceiling on
   this machine's memory bandwidth; binary halves the plane traffic.
2. **Blocking**: process 4–8 output rows per pass over `x` so activations stay in L1;
   decode is GEMV (seq=1) — optimise that shape first, prefill reuses it per token.
3. **int8 activation path** (optional, changes numerics): per-token absmax int8 like
   `bitnet.rs::ActQuant`, weights expanded to int8 {−1,0,1}, `vdotq_s32`. Measure logit
   drift against the f32 path before adopting.
4. **Loader**: build planes straight from the packed `u32` words (binary: sign = word bit;
   ternary: sign = bit 1 of each 2-bit code, nz = code != 1) instead of materialising `u8`
   codes; drop `bias` after deriving `s_g`. Load should fall from 194 s to well under a minute.
5. Then: tokenizer + chat template in a `bonsai_generate` example (tokenizer.json is in each
   pack; `tokenizers` crate already a dependency), and the 1-bit pack plausibility run
   (top-5 on the same prompt vs ternary, then greedy text).

Bench harness: `cargo run --release --example bonsai_probe -- experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 16`
prints parity for every layer and decode tok/s; `benches/kernels.rs` (criterion) is the place
for a `QuantLinear::matmul` micro-benchmark.
