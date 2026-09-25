# Bonsai 27B in Rust — handoff

Last verified: 2026-09-09 on the reference Mac (`the reference Mac`, Apple arm64, 64 GB).
Branch: `bonsai-weight-study` (stacked on `gemma4-kv-cache-decode`; both unpushed).

## Metal M2: whole-token GPU decode (2026-09-24)

`src/bonsai/metal_decode.rs` (`GpuDecoder`) runs a decode token as one command buffer:
embedding gather (+ inverse Hadamard) → 64 layers → LM head, ~580 serial dispatches, logits
read back. f32 activations; state (GDN conv/SSM, KV cache ≤ 4096 positions) lives on the GPU
and `load_state` seeds it from a CPU prefill. `examples/bonsai_metal_probe.rs` is the parity
+ throughput harness; `bonsai_generate --metal` is CPU prefill + GPU decode. Both need
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (runtime MSL compile).

- **Parity** (Bonsai 2 pack vs the mlx f32 oracle, prompt tokens fed one at a time from
  empty state): every layer ≤1.1e-4 rel, logits 2–3e-5, identical top-5, 24/24 greedy
  tokens equal to the CPU f32 path. Fast-math is off (`set_fast_math_enabled(false)`).
- **Speed (M5 Pro)**: **29.7 tok/s, 33.7 ms/token** — CPU int8 19.6, PrismML's own MLX
  pack runtime 22.3 on the same pack/prompt (its Bonsai 1 mlx-lm path was 32.9). Non-matvec
  work is 3.9 ms/token (`BONSAI_GPU_SKIP=qmv` ablation); the matvec streams 6.8 GB
  (codes + f16 scales) in ~30 ms ≈ 230 GB/s against a ~264 GB/s GPU DRAM ceiling.
- What mattered, in order: (1) `qmv16`: 2 rows per simdgroup, 16 lanes each — 5120-wide
  rows have 80 blocks, so 32-lane striding idles half the lanes on the last pass; R=4 rows
  per simdgroup (M1) was *slower* than R=2/R=1 — occupancy beats activation reuse here
  (22.1 → 26.4 tok/s). (2) merged matrices sharing an input (gate|up, q|k|v, qkv|z, a|b)
  and fused `resid_norm_rot` (residual add + RMSNorm + rotate, residual ping-pongs between
  two buffers so each 1024-block threadgroup can reduce the whole row) and `silu_mul_rot`:
  dispatches ~1240 → ~580 (→ 28.1). (3) GDN recurrence split 4× over dk (512 threads/head)
  and 4-simdgroup dense control projections (→ 29.7). f16 scales cut bytes 5.5% but gave
  no measurable time. Threadgroups per qmv (2/4/8/16 simdgroups) make no difference.
- Not done: fp16 activations for the matvec (halves x traffic; MLX does this), GPU prefill
  (prompt tokens currently go through `step` one at a time at decode speed, or through the
  CPU prefill + `load_state`), fusing conv+l2norm, kv_len > 4096 (threadgroup score buffer).

## Bonsai 2 27B (2026-09-24)

PrismML's Bonsai 2 (base Qwen3.8-27B, 84.78 vs Bonsai 1's 80.98 on the same 14 thinking
benchmarks) runs in the same engine: `experiments/bonsai/Ternary-Bonsai-2-27B-mlx-2bit`
(`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`, 8.6 GB incl. an unused FP16 vision tower).

- Architecture, tensor names and the 2-bit affine g128 packing are unchanged. Two format
  changes: (1) every packed matrix incl. `embed_tokens`/`lm_head` is stored in a blockwise
  **Hadamard-rotated basis** (block 1024, Sylvester WHT scaled `1/√1024`, ±1 `<name>.signs`
  per module; one sign vector per input width, shared by all modules of that width);
  the forward feeds `H·(signs⊙x)` and embedding rows take the inverse `signs⊙H·w`.
  (2) the GDN control projections `in_proj_a`/`in_proj_b` are dense F32 `[48, 5120]`.
- Engine: `Hadamard` on `QuantLinear` (`rotate_input` once per shared input, then
  `matmul_rotated`; unrolled 8-point first stage, scale fused into the last stage),
  `Proj::{Quant,Dense}` for the control projections (pooled row-dot), loader reads
  `config.modules` blocks + `.signs` and errors on a rotated pack without them.
  Loading Bonsai 2 without the rotation gives wrong output, not an error.
- Parity vs the pack's own MLX runtime in f32 (`dump_oracle_bonsai2.py`, stock mlx 0.32.0 /
  mlx-lm 0.31.3 / mlx-vlm 0.6.3 in `experiments/bonsai/.venv-bonsai2`; oracle in
  `experiments/bonsai/oracle_bonsai2_f32`): embedding bit-exact, all 64 layers ≤6e-5,
  logits 2.3e-5, identical top-5. int8 activations: logits 4.4e-3 (Bonsai 1: 1.2e-2 — the
  rotation flattens activation outliers), 5/5 top-5. Bonsai 1 packs unchanged (regression
  probe identical).
- Decode int8 (`bonsai_probe --int8 --decode 32`, same session): **19.2 tok/s** vs Bonsai 1
  19.8. Per step: rotation 1.5 ms, dense control projections 0.8 ms (was 9.5 ms through
  ndarray `dot`). `bonsai_generate --int8` answers correctly (thinking off via the new
  template's `enable_thinking`; the template also takes `reasoning_effort` medium/xhigh).
- **Decode streaming diagnosis (2026-09-24, M5 Pro 6P+12E, Bonsai 2 pack)**: the int8
  kernel is NEON-ALU-bound per core, not DRAM-bound. `bonsai_gemv_bench --int8`: 1 thread
  23 GB/s, 6 threads 109, 12 threads 193, 18 threads 213–220 — throughput follows core count
  up to the DRAM ceiling (`--membw` 244). The decode access pattern itself (pool row chunks
  over packed codes, new `--stream` mode) tops out at 214 GB/s with 64-row chunks and 231
  with 128; the real decode kernel streams ~177 GB/s (7.2 GB of codes + f32 scales per
  token in ~41 ms). Both ceilings put the CPU path at ≈24–25 tok/s; MLX's Metal path does
  32.9 on Bonsai 1 because the GPU streams at ~240 GB/s with negligible expansion cost.
  Landed: `QuantLinear::matmul_many` (gate|up, q|k|v, qkv|z rotated and int8-prepared once,
  one pool dispatch over all rows) and default `BONSAI_MIN_ROWS` 64 → 128. Repeat-mode
  decode (`--repeat 3 --warmup 2`): 18.2–18.5 → **19.6 tok/s** (Bonsai 2); Bonsai 1 19.0;
  `BONSAI_THREADS=12` is within noise of 18. int8 parity unchanged (bit-identical logits).
- Oracle quirks: `runtime/artifact.load_model` rejects the pack (checks `schema_version == 1`,
  pack says 2) — `vision_artifact.load_vl_model(load_processor=False)` works and needs
  `cache=lm.make_cache()` for the attention layers. No 1-bit Bonsai 2 pack exists yet.

## State

- `src/bonsai.rs` runs PrismML's Bonsai 27B (Qwen3.6-27B hybrid: 48 Gated DeltaNet +
  16 gated-GQA attention layers, SwiGLU, untied LM head) directly from the MLX packs.
  Weights stay packed as bit-planes (sign + optional non-zero) with per-group f32 scales.
  Ternary pack ≈ 8 GB resident, binary ≈ 4.3 GB. Stateful prefill/decode (conv + SSM state,
  KV cache).
- Parity vs mlx-lm float32 on the ternary pack: embedding bit-exact, all 64 layers and logits
  ≈1e-5 relative, identical top-5 (`experiments/08_bonsai_weight_study/REPORT.md`,
  "Rust engine parity").
- Loader rebuilt (2026-09-09): full ternary **193.4 s → 1.6 s** (2.1 s before the code
  pass-through), binary **1.3–1.7 s**
  with warm filesystem caches. Header/file reused, planes extracted directly from packed bytes.
- Current decode (2026-09-09, end of day): **int8 ~19 tok/s ternary (17.6–19 across runs),
  f32 4.1**; prefill int8 ~30 tok/s at 85 tokens. mlx-lm Metal reference: 32.9. Day started
  at 1.0 tok/s. History below is in order of landing.
- **1-bit pack verified against PrismML's MLX fork (2026-09-09)**: fork built into
  `experiments/bonsai/.venv-prism` (recipe below), 1-bit generates on Metal at **51.7 tok/s**;
  its f32 per-layer dump (`experiments/bonsai/oracle_1bit_f32`, same 5 tokens) vs our engine:
  embedding bit-exact, all 64 layers ~1e-5, logits 8.6e-6, identical top-5
  (`experiments/08_bonsai_weight_study/results/probe_1bit_f32.txt`). Our int8 mode: logits
  1.2e-2, 4/5 top-5. Two unrelated implementations of the 1-bit format agree to rounding.
- Fork build recipe: `git clone -b prism https://github.com/PrismML-Eng/mlx.git mlx-prism`,
  `uv venv .venv-prism --python 3.12`, `uv pip install setuptools wheel cmake nanobind`, then
  `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer uv pip install -e mlx-prism/
  --no-build-isolation` (3 min). Needs Xcode.app's Metal compiler: `xcode-select` here points
  at CommandLineTools (hence `DEVELOPER_DIR`), and Xcode 26 needs
  `xcodebuild -downloadComponent MetalToolchain` once (no sudo). The fork is mlx 0.31.2-dev, so
  pin **mlx-lm 0.31.1** (`--no-deps`, then deps); 0.31.3 needs `mx.new_thread_local_stream`.
  Both dirs are under the gitignored `experiments/bonsai/`.
- `examples/bonsai_generate.rs` (2026-09-09): chat template (thinking off unless `--think`),
  tokenizer, prefill, streaming greedy decode. Ternary and **1-bit pack both produce coherent
  answers** (1-bit is otherwise unrunnable: mlx-lm rejects it). int8: prefill ~17 tok/s,
  decode ~6.5 tok/s (ternary) / ~6.8 (1-bit); f32: prefill ~6 tok/s, decode ~3.9 / ~4.3.
- Prefill kernels (2026-09-09, after Codex's loader): `row_dot<TERNARY, N>` / `row_dot_i8<TERNARY, N>`
  take blocks of `N ≤ 4` tokens; weight masks / `t` are expanded once per word and shared.
  int8 microbench per token on 17408×5120: 0.45 ms (N=1) → 0.15 (seq 4) → 0.11 (seq 16);
  f32 only 0.78 → 0.57 (ALU-bound, the shared part is small). 40-token prompt prefill:
  int8 ~20 tok/s. Decode is the N=1 instantiation; single-thread timings unchanged.
  Multi-thread numbers on this machine swing ±15% when other agents' runs share cores
  (load avg ~9 during the last measurements) — use `RAYON_NUM_THREADS=1` for kernel A/B.
- **Spin/park row pool (2026-09-09, latest)**: `src/bonsai/pool.rs` replaces rayon on the decode
  path (`rows_par` matmuls and the GDN recurrence). Workers claim row chunks with one CAS on
  a packed `(epoch, next_row)` word, completion is counted in rows, workers spin ~2 ms then
  park. Rayon cost ~100 µs wake+join per call × ~500 calls/token. `rows` lives inside the state word: keeping it in a
  separate field let a worker claim rows of a finished job with the *next* job's row count
  (intermittent out-of-range panic; `pool_claims_never_cross_jobs` covers it), and a
  worker panic is caught, counted and re-raised on the caller. **Lesson**: never mix a
  spinning pool with rayon on the same path — with the recurrence still on rayon it starved
  to 42 ms/token. Decode int8: 7.6 → **12.9 tok/s** (probe), 1-bit **13.7**, f32 3.7.
  Decode matmul 59–76 ms/token ≈ 90–110 GB/s cold weights; DRAM ceiling measured 245 GB/s
  (`bonsai_gemv_bench --membw`). `BONSAI_MIN_ROWS` (default 64) sets rows per chunk; on the real
  model 16 → 14.6, 32 → 15.4, 64 → 17.4, 128 → 18.0, 256 → 17.1 tok/s (4-row chunks halved
  the square-shape bench: prefetcher restarts). Attention heads and the int8 activation
  prep also run on the pool; attention stays serial while `repeat_probe` is collecting
  (its collector is thread-local).
- Pool dispatch cost (`bonsai_gemv_bench --pool`, 80 chunks, empty job): 19.8 µs when
  epoch/claims/done shared one cache line (18 spinners bounced it on every CAS) → 7.3 µs
  with each on its own 128-byte line and per-worker batched `done` adds. Decode does ~500
  runs/token, so this was ~6 ms/token. `BONSAI_THREADS=N` sizes the pool (1 = caller only,
  the right way to A/B kernels; `RAYON_NUM_THREADS` no longer affects decode).
- int8 ternary via I8MM `usdot` (`row_dot_usdot`, auto when `i8mm` is detected,
  `BONSAI_NO_USDOT=1` to compare): codes consumed almost as packed — one `and` per 2-bit
  field, four scaled accumulators shifted back at group end, Σx subtracted. 8 ops/64
  weights vs 10 for the tbl path. Bench +10% all-core, decode unchanged (not ALU-bound
  there); kept as the default since it is never slower. Single-thread both kernels sit at
  ~1.1 ms per 89M weights ≈ 2.5 NEON ops/cycle — something other than op count limits one
  core (dot-unit throughput or frontend), not yet identified.
- GDN recurrence: heads in parallel on the pool, decay fused into the kv_mem pass (2 passes
  over S instead of 3). Prefill 8.4 → 1.35 ms/token, decode 9.2 → 2.2. Numerics identical.
- Small-projection serial cutoff (`rows_par`, ≤1M weights): within run-to-run noise
  (6.77 / 6.15 vs 6.42 tok/s), kept for the reasoning, no measured gain claimed.
- Latest 3×32-step, 4-warmup controls: median **3.118 tok/s** f32, **6.419 tok/s** int8.
  Profiled int8 median **7.278 tok/s**; between-run variability prevents a matched speedup claim.
  Historical measurements: 3.9 / 6.8 tok/s CPU, **32.9 tok/s** mlx-lm Metal (not rerun).
  See `experiments/08_bonsai_weight_study/LOADER_BENCHMARK.md` and its raw results.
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
| `examples/bonsai_probe.rs` | `PACK ORACLE [n_layers] [--decode N] [--int8] [--repeat N] [--warmup N] [--profile] [--trace] [--load-only]` |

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
  codes {0,1,2} (code 3 rejected by the new loader). An F16-underflow exception in embedding
  row 178519 violates the ternary relation; the new loader preserves `from_mlx`'s max-code
  scaling/rounding for exceptional affine groups. Do not remove that fallback.
- Repo is not rustfmt-clean: use `rustfmt <file>`, never bare `cargo fmt`.

## Metal path: M1 done (`src/bonsai/metal_gemv.rs`, 2026-09-09)

- `metal` crate 0.33 (macOS-only dependency); kernels compiled from an embedded MSL string
  at `MetalCtx::new()`. `MetalCtx::upload(&QuantLinear)` copies codes+scales into shared
  buffers; `matvec(&w, x, n, reps)` runs up to 4 tokens synchronously.
- Kernel: one simdgroup per 4 rows, lanes stride 16-byte code blocks, codes expanded in
  registers (`uint4` shift/mask → `float4`), `float4` dots against f32 activations shared by
  the 4 rows, per-lane `scale·blockdot`, `simd_sum`. Template-instantiated per token count.
- Parity vs the CPU f32 path on real layer-0 weights: **~2e-7** on both packs
  (`cargo run --release --example bonsai_metal_check -- PACK`). Steady-state
  **169–194 GB/s** (ternary), ~100 (1-bit); DRAM ceiling 264. **GPU clocks ramp over tens of
  ms** — the first shape measured is 2–3× slow; warm up before timing.
- Per-call sync (commit + wait) is ~200 µs: **M2 must submit a whole token per command
  buffer.** Needs `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` when
  `xcode-select` points at CommandLineTools (Metal compiler); the `metal` crate pulls
  `block 0.1.6`, which rustc flags as future-incompatible.
- Not done: fp16 activations (MLX uses them; halves x traffic), 1-bit kernel tuning, any
  non-matvec kernel.

## Metal kernel sources to mine for M2+ (surveyed 2026-09-19)

Geometry for the 16 attention layers (from `text_config` of the Qwen3.6 packs): `head_dim=256`,
16 Q heads / 2 KV heads (GQA factor 8), full attention every 4th layer; the other 48 are
Gated DeltaNet (`linear_key_head_dim=128`, `linear_value_head_dim=128`). Both sources below are
MIT and embed their kernels as plain MSL strings with flat buffer args, the same shape as
`metal_gemv.rs`, so they lift by copy rather than by linking.

- **GQA decode attention** — `mlx_mfa/gqa_decode_cider.py` (pip `mlx-mfa` 2.62.1, in the
  system Python 3.12 site-packages; port of Mininglamp `cider_sdpa_vector_2pass`). ~300 lines:
  pass 1 = split-KV partial softmax, one threadgroup column per KV head serving all `gqa`
  Q heads (`grid=(Hkv*32, B*gqa, blocks)`, `threadgroup=(32, gqa, 1)`), so K/V are read once
  per group; pass 2 reduces partials. Inputs `q [B,Hq,1,D]`, `k/v [B,Hkv,S,D]`, params,
  scale. D is a template substitution — tuned at 64/128, so instantiate at 256 and check
  register pressure. Decode-only (`N_q == 1`).
- **Gated DeltaNet recurrence** — `mlx_lm/models/gated_delta.py` (mlx-lm 0.31.3). The kernel
  behind the 32.9 tok/s mlx-lm reference; nothing in mlx-mfa covers this and it is 3/4 of the
  model. Read this first when the recurrence kernel comes up.
- **Do not fuse dequant into attention.** mlx-mfa's TurboQuant decode notes (`tq_decode.py`)
  measured on M5 that materializing dequantized K/V and running a dense vector attend is
  7.6–8.3× faster than a fused low-bit attend. Keep the KV cache fp16; spend effort on
  matvec + recurrence.
- **Skip**: mlx-mfa's STEEL/NAX prefill kernels (inside its C++ ext, bound to MLX
  arrays/streams — a port, not a copy; short chat prefill is fine on a plain causal kernel
  first) and its SageAttention int8 Q/K path (no int8 GEMM on Apple GPUs, float accumulation).
- mlx-mfa's own `patch_mlx_lm()` was benchmarked on Qwen3.6-35B-A3B-4bit here: prefill flat,
  decode 96 → 76 tok/s (M5+ routes D128/decode back to Apple SDPA plus Python overhead).
  Not for serving; reference source only.

## Portability (untested)

All NEON kernels are `cfg(target_arch = "aarch64")` with a scalar fallback
(`row_dot_reference`), so the engine should build and run slowly on x86 Linux/Windows.
Nobody has tried: a `cargo check --target x86_64-unknown-linux-gnu` from the Mac stops at
the `tokenizers` crate's C deps (`onig_sys`, `esaxx-rs`), not at our code. The natural
x86 port is the int8 path on AVX-512 VNNI (`vpdpbusd` ≙ `usdot`) with the lane permutation
redone. CUDA: llama.cpp mainline already has Q1_0 (1-bit) and Q2_0 (ternary) kernels, so
that route may be a pack-to-GGUF export rather than our own kernels.

## Sidecar / Declarative-Attention surfaces (`src/bonsai/attention_ctl.rs`)

For the read-head experiments (docs/INFERENCE_SIDECAR_RESEARCH.md) and Declarative
Attention (arXiv 2609.02737; Qwen-3.6-27B is Bonsai's base). All idle on the parity path.

- `start_mass(chunks)` / `finish_mass()`: per (layer, head, query position) softmax mass per
  context chunk + an outside bucket, collected on the calling thread (attention goes serial
  while active, as with `repeat_probe`).
- `set_hidden(ranges)`: key positions hidden from the 16 attention layers (GDN untouched).
- `parse_mode` / `hidden_for`: the DA tag state machine (`<global>`, `<focus magic_chunks="2,7">`,
  `<local>`, closing tags → global), transition on the closing `>`.
- `bonsai_generate --chunks 0,2048,4096 [--mass-out FILE] [--da] [--hide a-b]`: chunk
  boundaries are token positions; `--mass-out` writes JSON lines during decode; `--da` seeds
  the mode from any tag in the prompt and follows tags in the output; `--hide` is a fixed mask.
  The DA prompt format itself (tool-call transcript, "Magic Chunk N") is not built in yet —
  it is in the paper's Appendix F.
- KV cache is preallocated per attention layer (`KvCache`, capacity doubling, no per-token
  concatenate). Hidden ranges are skipped as whole spans (their keys are never read);
  `set_block_size(N)` / `--block N` rounds masks to KV blocks the paper's way (kept spans
  outward). `take_stats()` / the generate summary report attended vs skipped keys — the
  paper's headline metric — for prefill and decode separately.
- Proposed first experiment: same prompt vanilla (`--mass-out`) and under the declared mask
  (`--da`); compare per-chunk mass with the declared focus set. Disagreements are the
  sidecar's training signal, weighted by task correctness.

## GEMV kernels (`src/bonsai.rs`, `mod neon`)

- **Weight layout (2026-09-09, later)**: `QuantLinear` holds packed codes in the MLX word
  order (ternary 2 bits/weight, code 0/1/2 = −1/0/+1; binary 1 bit), not bit-planes.
  The loader hands the MLX words straight to `from_codes` (only exceptional affine groups are
  rewritten in place); `from_planes` remains for `from_mlx`/tests. Load: ternary 1.6 s,
  binary 1.2 s. int8 expands a 16-byte block with
  nibble `tbl` lookups (ternary 6 ops / 64 weights, binary 10 / 128); the f32 kernel
  recovers sign/nz words by scalar bit compaction on the integer ports (free next to NEON).
  Single-thread int8 ternary 17408×5120: 1.58 → 1.10 ms; decode 6.4–6.8 → 7.2 tok/s.
- **int8 drift metric is order-sensitive**: the codes-layout kernel changed the probe's int8
  logit error 1.2755e-2 → 1.317e-2 and swapped a near-tie in top-5, although both kernels
  match an exact integer reference on real layer-0 weights to 1e-7
  (`examples/bonsai_kernel_check.rs`). Different sdot lane partitions perturb sums at 1e-7,
  which flips activation rounding through 64 layers. Treat int8 drift as ±5% noisy.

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
  `--full-shapes` covers all 497 projection calls including the LM head, using 100 iterations.
  One Rayon worker is not core-pinned; synthetic effective GB/s is not measured DRAM bandwidth.

## Next

Research direction: [inference sidecars](INFERENCE_SIDECAR_RESEARCH.md) captures the
operation-focused observation → evaluation → detector-training proposal and its
boundaries. Fable can continue execution optimization independently of that work.

Opt-in first compression probe: `bonsai_probe ... --decode 32 --warmup 4 --int8
--repeat-probe` records values occurring >4 times within a head's pre-softmax
score row, without changing tensors or weights. See
`experiments/08_bonsai_weight_study/REPEAT_PROBE.md`; detection overhead is included
in probe timing, so omit this flag for throughput studies.

1. **Metal M2 is done (29.7 tok/s)**; see "Metal M2" above. Next on the GPU: fp16
   activations in `qmv16`, GPU prefill (batched matvec N>1 exists in M1's `qmv_body`),
   conv+l2norm fusion, longer contexts. The CPU int8 decode is ALU-bound at ~80% of its
   streaming ceiling (see "Decode streaming diagnosis" under Bonsai 2); its remaining items
   are ≤5% each.
2. **Real per-shape matmul/cache costs**: full-shape int8 microbench projects 115.5 ms/step;
   real matmuls take 123.2 ms in the short-context profile, plus ~14.1 ms other work.
   Study this gap and larger contexts. Cold-storage load latency remains unmeasured.
3. **int8 accuracy knobs** if 1e-2 drift is too much: per-64 activation groups (2 extra ops
   per 64 lanes), or keep down_proj (17408-wide, heavy-tailed) on the f32 path.
4. **Generation quality**: sampling (temperature/top-k, see `gemma4_generate.rs`), multi-turn
   chat loop, `<think>` handling; compare 1-bit vs ternary answers on a fixed prompt set.

Generate: `cargo run --release --example bonsai_generate -- PACK [--prompt TEXT] [--max-tokens N] [--int8] [--think] [--raw] [--profile]`
Kernel exactness on real weights: `cargo run --release --example bonsai_kernel_check -- PACK`
Bench harness: `cargo run --release --example bonsai_probe -- experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 16 [--int8]`
prints parity for every layer and decode tok/s.
