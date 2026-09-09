# Packed loader rebuild and CPU benchmark study

2026-09-09; Apple M5 Pro, 18 logical CPUs, 64 GiB RAM; release build, branch
`bonsai-weight-study`, baseline commit `8f2bc97` plus the accompanying changes.

## Findings

- Full ternary load: **193.4 s → 1.7–2.1 s**, approximately 100× faster in these
  runs. Binary load: **1.7, 1.4, 1.3 s**. These are filesystem-cache-warm results,
  not cold-storage measurements. No cache eviction was forced.
- Ternary oracle parity survives: embedding bit-exact, maximum layer relative
  Frobenius error **1.774e-5**, logits **5.125e-6** with f32 activations. Int8
  maximum layer error **2.497e-2**, logits **1.2755e-2**, unchanged at reported
  precision from baseline. Both modes retain oracle top-five `[283,198,11,8,271]`.
- All 12 short-context trial continuations match across f32/int8 and profiling
  on/off. Each executes 4 warmup + 32 measured decode steps from the same prompt;
  the logged 33 IDs include the prediction entering the measured interval.
- Int8 profiling attributes **89.7%** of decode wall time to matmul calls,
  including activation preparation and Rayon scheduling. Recurrence is **6.2%**;
  activation preparation is **1.5%**, already included in matmul. The handoff's
  inferred non-matmul 30% is not a measured category and overstates this fraction.
- The small `48×5120` control projections are a useful next experiment: **90 µs**
  with 18 workers versus **14 µs** with one in the ternary/int8 microbenchmark.
  They occur 96 times per decode step. A serial cutoff could save time; the
  potential ~7 ms/step is an estimate, not an implemented or measured engine gain.

## Loader

`BonsaiLoader` opens the file and parses its header once. Binary words become
sign-plane words directly. Ternary words undergo parallel even/odd bit
compaction: high bits give positive lanes, inverted low bits give nonzero lanes.
Code 3 is rejected. There is no intermediate byte per weight and no unpacked
`Vec<u32>` copy. Scales are converted once and retained; biases are temporary.
Resident weight representation and inference arithmetic are unchanged.

One real-pack exception prevents blindly assuming `bias = -scale`: embedding
row **178519**, all 40 groups, has F16 scale `1.1920928955078125e-7` and bias
`-5.960464477539063e-8`. Exceptional affine groups retain the old tensor-wide
maximum-code scaling and rounding, operating directly on their packed bytes.
Normal groups use the fast path. The configured bit width selects the alphabet,
so 2-bit tensors without code 2 retain zero lanes; the old maximum-code heuristic
could misclassify these as binary. Regression coverage includes this case,
binary/ternary bit order, zero scales, degenerate code alphabets, malformed
encodings and actual safetensors reads. The generic study decoder
`mlx_quant::load_quantized` remains available as a reference.

## Decode measurements

The prompt is the oracle's `785,6722,315,9622,374`. Each trial rebuilds state,
prefills the prompt, performs 4 untimed decode steps, then times 32 one-token
forward calls **including LM head and greedy argmax**. Measured input positions
are 9–40. Three trials per configuration; 18 Rayon workers.

| Run | Median tok/s | Range |
|---|---:|---:|
| f32, timers off | 3.118 | 3.103–3.273 |
| int8, timers off | 6.419 | 6.352–6.427 |
| int8, timers on | 7.278 | 7.207–7.362 |

Baseline int8 was 7.731 tok/s over 16 steps without warmup. Different run lengths,
context positions and machine conditions prevent treating that as a matched
decode regression comparison. The loader speedup is not a decode speedup.
The profiled run being faster than the unprofiled control demonstrates between-run
variability; these data cannot isolate timer overhead. No CPU affinity, frequency,
thermal state or other application activity was controlled. Task benchmarks ran
sequentially. A short compile overlapped the exploratory f32 profiled run, so its
throughput is excluded above; its raw output is retained for parity checks.
Compilation/tests also overlapped part of the baseline's long load. No Metal
benchmark was rerun; the handoff's 32.9 tok/s remains historical.

Mean int8 profile over three short-context trials:

| Component | ms/step | Wall share |
|---|---:|---:|
| Matmul, including preparation and scheduling | 123.182 | 89.70% |
| ↳ Int8 activation preparation (subset) | 2.010 | 1.46% |
| GDN recurrence and gated norm | 8.531 | 6.22% |
| GDN convolution and state setup | 2.033 | 1.48% |
| MLP elementwise work | 1.371 | 1.00% |
| Attention core, q/k normalization, RoPE application and cache | 1.344 | 0.98% |
| Layer/final RMSNorm | 0.453 | 0.33% |
| Other: embedding, residuals, argmax, remaining allocations/timer overhead | 0.412 | 0.30% |

Timers run on the calling thread and surround whole operations, including the
wait for Rayon workers. They do not measure CPU cycles or separate kernel time
from scheduling inside matmul. Activation preparation is nested and must not be
added to its parent. Disabled timers do not read the clock. GDN trace-buffer
allocation/writes already present in normal inference fall within recurrence.

### Longer cache context

Repeating with `--warmup 128 --decode 32 --repeat 3 --profile --int8` measures input
positions 133–164. Median **5.989 tok/s**, range **5.776–6.137**; the three measured
continuations are identical. Attention/cache work averages **7.982 ms/step**
(~4.76% of wall time), versus 1.344 ms at positions 9–40. Matmul still accounts for
~86.1%. Matmul and recurrence also slowed between these runs, so total throughput
change cannot be attributed solely to context length. This is a short-context
scaling check, not a long-context or extended-generation accuracy validation.

## Full-shape microbenchmarks

`--full-shapes` covers all **497 matmul calls per decode step**, including the
LM head. Each matrix receives one warmup and 100 measured calls. Synthetic planes
are reused, so cache residency differs from a full-model sweep; effective GB/s
counts plane and scale bytes and is not measured DRAM bandwidth. Nonzero planes
are formed by OR-ing pseudorandom words (nominally 75%, not the previously claimed
two-thirds). Neither CPU core placement nor independent repetitions are controlled.

| Alphabet / activations | 18-worker projection, ms/step | 1-worker projection, ms/step |
|---|---:|---:|
| Ternary / f32 | 276.055 | 2111.296 |
| Ternary / int8 | 115.488 | 538.789 |
| Binary / f32 | 250.066 | 1472.136 |
| Binary / int8 | 109.763 | 400.830 |

Ternary/int8 projects **8.659 tok/s from matmuls alone**. Actual profiled matmuls
take 123.182 ms/step, ~7.7 ms longer, plus ~14.1 ms of non-matmul work. Thus the
projection gap combines non-matmul work with differences in real matmul costs;
it cannot all be assigned to recurrence or serial quantization. Investigate
small-projection scheduling first, then compare real per-shape timings/cache
behavior. One worker here means one Rayon worker, not a pinned performance core.
Binary numbers are synthetic kernel and real-loader measurements only; binary
model accuracy still lacks an oracle.

## Reproduce and raw evidence

```bash
cargo build --release --example bonsai_probe --example bonsai_gemv_bench
target/release/examples/bonsai_probe experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 32 --repeat 3 --warmup 4 --profile --int8
# Omit --profile for the control; omit --int8 for exact-f32 activations.
target/release/examples/bonsai_probe experiments/bonsai/Bonsai-27B-mlx-1bit - --load-only
target/release/examples/bonsai_gemv_bench --full-shapes --int8
RAYON_NUM_THREADS=1 target/release/examples/bonsai_gemv_bench --full-shapes --int8
# Omit --int8 for f32; numeric positional argument selects sequence length.
```

Raw output under `results/`:

- [Baseline excerpt](results/loader_baseline.txt).
- [Int8 profile](results/loader_decode_int8.txt), [f32 exploratory profile](results/loader_decode_f32.txt).
- [Int8 control](results/loader_decode_int8_unprofiled.txt), [f32 control](results/loader_decode_f32_unprofiled.txt).
- [Int8 at context position 133](results/loader_decode_int8_context133.txt).
- [Binary loader](results/loader_binary.txt).
- [Int8 / 18 workers](results/gemv_full_int8_18.txt), [int8 / 1 worker](results/gemv_full_int8_1.txt).
- [f32 / 18 workers](results/gemv_full_f32_18.txt), [f32 / 1 worker](results/gemv_full_f32_1.txt).

Validation: `cargo test` completed with **499 passed, 17 ignored, zero failures**,
including all eight Bonsai tests. Four loader tests were added. File-scoped
`rustfmt --check` and `git diff --check` pass. The two unused-variable warnings in
`src/bitnet.rs` predate this change. [Full test output](results/loader_tests.txt).
