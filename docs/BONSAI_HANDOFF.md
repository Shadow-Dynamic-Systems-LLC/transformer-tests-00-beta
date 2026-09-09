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
- Speed (2026-09-09, M5 Pro 6P+12E): **3.9 tok/s** exact-f32 NEON decode, **6.8 tok/s** with
  `--int8` activations, vs **32.9 tok/s** mlx-lm Metal. Load still ~190 s.
- int8 path (`set_int8_activations(true)`, probe `--int8`): per-128-group absmax int8
  activations + `sdot`. Drift vs oracle: layers ≤2.5e-2 rel, logits 1.3e-2, cos 0.99994,
  top-5 and 16 greedy tokens identical to the f32 path. Opt-in only; f32 path is exact (1e-5).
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

## GEMV kernels (`src/bonsai.rs`, `mod neon`)

- `row_dot<TERNARY>` (exact f32): per 4 lanes `cmtst`(neg) → `vbsl`(x, −x), `cmtst`(nz) →
  `vand`, `fadd`; 5 ALU ops ternary / 3 binary, 4 accumulators per group, `fmla` by group
  scale. `cmtst` is inline asm — LLVM lowers `vtstq_u32` to `and`+`cmeq` and spills.
  Measured at the NEON ALU ceiling (~3.7 of 4 vector ops/cycle, 13 G weights/s per P-core);
  all cores ≈130 G weights/s ⇒ the 4 tok/s is **compute-bound, not bandwidth-bound**.
- `row_dot_i8<TERNARY>`: each 64-bit word broadcast once; chunk k (16 lanes) tests bit
  `2k + (j>>3)` of byte `j&7`, so `t = cmtst(neg) − cmtst(pos)` ∈ {−1,0,1} then `sdot`
  (inline asm; `vdotq_s32` is unstable). ~4.5 ops per 16 weights. Activations are permuted
  to that lane order in `matmul_i8` (`perm[64]` table). 60–80 GB/s effective on the big
  shapes; per-call overhead dominates 5120² (~0.3 ms).
- Threads: rayon (`rows_par`, `with_min_len(4·seq)`); P/E cores differ ~3× so static
  chunks stall. Row-blocking was skipped: loads are not the bottleneck.
- Bench without loading the model: `cargo run --release --example bonsai_gemv_bench [-- seq] [--int8]`
  (synthetic planes at Bonsai shapes, prints ms and GB/s; `RAYON_NUM_THREADS=1` for per-core).

## Next

1. **Profile the non-matmul 30%**: int8 matmuls project to ~9 tok/s but decode measures 6.8;
   GDN recurrence / attention / norms / the serial activation quantise are the suspects.
2. **Loader**: build planes straight from the packed `u32` words (binary: sign = word bit;
   ternary: sign = bit 1 of each 2-bit code, nz = code != 1) instead of materialising `u8`
   codes; drop `bias` after deriving `s_g`. Load should fall from 190 s to well under a minute.
   Independent of kernel work — good to delegate.
3. **int8 accuracy knobs** if 1e-2 drift is too much: per-64 activation groups (2 extra ops
   per 64 lanes), or keep down_proj (17408-wide, heavy-tailed) on the f32 path.
4. Tokenizer + chat template in a `bonsai_generate` example (tokenizer.json is in each pack;
   `tokenizers` crate already a dependency), then the 1-bit pack plausibility run.

Bench harness: `cargo run --release --example bonsai_probe -- experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 16 [--int8]`
prints parity for every layer and decode tok/s.
