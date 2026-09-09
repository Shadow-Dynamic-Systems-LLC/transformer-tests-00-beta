# Bonsai on Metal: scoping (2026-09-09)

Question: how to get past the CPU engine's ~19 tok/s (ternary) / ~21 (1-bit) decode, and
where the sidecar / Declarative-Attention research should live. Numbers below are measured
on the reference Mac (M5 Pro, 20 GPU cores, 64 GB) unless marked.

## Ceilings (measured)

| | CPU (Rust, now) | GPU |
|---|---|---|
| streaming bandwidth | 245 GB/s (`bonsai_gemv_bench --membw`) | 264 GB/s (`mx.sum` over 2 GB) |
| 2-bit quantized matvec | ~150 GB/s cold in decode, 205 warm | 265 GB/s (MLX `quantized_matmul`, 20 chained) |
| ternary 27B decode (7.6 GB/token) | 19 tok/s | **~35 tok/s ceiling**; mlx-lm measures 32.9 |
| 1-bit 27B decode (4.3 GB/token) | 21 tok/s | **~60 tok/s ceiling** |
| per-dispatch sync (`mx.eval` of a trivial op) | — | ~250 µs |

Both processors share the same memory; the GPU wins only because its matvec runs at the
ceiling while the CPU kernel sits at ~60% of it. Ternary gains ≤1.8×, 1-bit ≤3×. Nothing
here beats the bandwidth ceiling; that needs smaller weights or fewer weights read per token
(speculative decoding, Declarative Attention, sparsity).

The 250 µs sync kills any per-layer CPU↔GPU hybrid: 64 layers × 0.25 ms = 16 ms/token, most
of the budget. A GPU path must submit a whole token (or more) as one graph / command buffer.

## What exists

- **Stock mlx-lm** runs the ternary pack at the ceiling. The whole Qwen3.6 hybrid is on GPU:
  Gated DeltaNet is an `mx.fast.metal_kernel` (`mlx_lm/models/gated_delta.py`), attention is
  MLX's SDPA, quantized linears are `mx.quantized_matmul`. 1-bit is refused
  (`bits 1 not supported`).
- **PrismML MLX fork** (`github.com/PrismML-Eng/mlx`, branch `prism`, pushed 2026-07-23)
  adds 1-bit affine `qmv`, a small-batch `qmv_wide` (routed by bit-width; 1-bit keeps the
  specialised qmv), and a fused `spec_decode_verify` op. Upstream PR
  [mlx#3161](https://github.com/ml-explore/mlx/pull/3161) is pending. `Bonsai-demo/setup.sh`
  builds it automatically; PrismML's own kernels are the reference for 1-bit throughput.
- **`mx.fast.metal_kernel`** (JIT Metal from Python, in our mlx 0.32.2) — mlx-lm already
  ships a ternary `BitLinear` matvec this way (`bitlinear_layers.py`), i.e. a custom 1-bit
  matvec needs no fork build.
- **Our Rust engine** is the only independent implementation of the 1-bit pack that runs
  today, with layer-level parity tooling (`bonsai_probe`), exact-integer kernel checks and
  the analysis surfaces (`attention_ctl`: per-chunk mass, visibility mask, DA state machine,
  attended-key counts). No Metal crates in the tree.

## Options

**A. Adopt the PrismML fork for the research track** (days). `setup.sh` or a manual build
of branch `prism` into `experiments/bonsai/.venv`; mlx-lm then loads the 1-bit pack. Gets
1-bit at ~55 tok/s with zero kernel work and puts the sidecar / DA experiments where
autograd lives (Python, backprop observation later). Risk: fork drift until #3161 merges;
our engine becomes the parity oracle for 1-bit (roles flip from the ternary work).

**B. 1-bit via `mx.fast.metal_kernel` on stock MLX** (1–2 days). ~150 lines of Metal: one
threadgroup per row block, sign bits consumed as packed, fp16 activations, simdgroup
reduction; monkeypatch `QuantizedLinear` for `bits == 1`. Expect ~80% of the fork kernel.
Only worth it if building the fork is unacceptable; otherwise A dominates.

**C. Rust-native Metal backend** (weeks). `objc2-metal` (or `metal-rs`); weights stay in
place (unified memory, `newBufferWithBytesNoCopy` on page-aligned `Vec`s — our packed-code
layout is already the right one, sign/nz recovered in-kernel like `row_dot_usdot`); one
command buffer per token with kernels for: quantized matvec (N≤4 token blocks), GDN conv +
recurrence (state resident on GPU), attention with the block visibility mask, RMSNorm/SwiGLU/
gates fused. Milestones: M1 matvec + parity on layer-0 projections (~1 week); M2 whole-token
graph, parity on all 64 layers (2–3 weeks); M3 analysis surfaces on GPU (mass, masks,
counters) (~1 week). Payoff: one codebase, the analysis surfaces carry over, no Python at
serve time. Ceiling identical to MLX.

**D. Hybrid CPU engine + Metal matvec only.** Dead on the sync cost above unless GDN,
attention and norms also move to GPU — at which point it is C.

## Recommendation

1. **Now: A.** Build the PrismML fork into the venv, confirm the 1-bit pack runs, cross-check
   its logits against our engine (`bonsai_probe` style dump). The sidecar and DA work then
   runs on MLX at full speed and our engine stays the CPU cross-check and label generator.
2. **If a Rust GPU engine is wanted: C, milestone M1 first**, decided after A shows how
   much of the research needs surfaces MLX cannot expose cheaply. Do not start B.
3. **Beyond the ceiling** (either stack): speculative decoding with the 1-bit pack drafting
   for ternary (same tokenizer, same architecture, 2× cheaper per token — PrismML's fork
   already has the verify op), and DA-style KV skipping for the 16 attention layers at long
   context.

## Status (same day)

A is done: fork built (3 min once the Metal toolchain was present), 1-bit runs on Metal at
51.7 tok/s, and our engine matches the fork's f32 reference on the 1-bit pack to ~1e-5 with
identical top-5 — see BONSAI_HANDOFF.md for the recipe and evidence file.
M1 is done the same day: `src/bonsai/metal_gemv.rs`, parity ~2e-7 on layer-0 projections of
both packs, 169–194 GB/s steady state (ternary). Next: M2 (whole-token command buffer).

## Open questions (resolved ones struck)

- ~~Fork build toolchain~~ manual editable install works; needs `DEVELOPER_DIR` → Xcode.app
  and the Metal Toolchain component; pin mlx-lm 0.31.1.
- ~~1-bit pack semantics~~ embedding is bit-exact against the fork, so the exceptional row
  and the `scale = 2 s_g, bias = −s_g` derivation are confirmed.
- GPU-side per-chunk attention mass needs a custom SDPA or a probe layer; MLX's fused SDPA
  does not expose scores. Cheap alternative: run the mass extraction on our CPU engine only.
