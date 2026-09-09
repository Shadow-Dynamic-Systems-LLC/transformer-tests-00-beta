# First compression-opportunity probe

The core weights and attention arithmetic remain unchanged. An opt-in observer
examines each head's causally valid, scaled Q·K score row **before softmax**.
It emits an event for a bit pattern occurring **at least five times in that row**.
Occurrences need not be consecutive; nothing is counted across rows or steps.

Events identify layer, head, absolute query position, first matching key position,
f32 bits, occurrence count and row length. Signed zeros and different NaN payloads
are distinct patterns. Masked/future positions are excluded. No tensor is altered.

Collection runs on the inference calling thread, capped at 256 events per trial,
with discarded-event and scanned-row/value counters. The per-row frequency table
uses memory proportional to row length and is dropped after each observation.
Telemetry prints after measured decode. Detection overhead **is included** in
reported throughput; this mode is for observation, not clean benchmarking.
Disabled collection creates no frequency tables and reads no clock.

```bash
cargo build --release --example bonsai_probe
target/release/examples/bonsai_probe experiments/bonsai/Ternary-Bonsai-27B-mlx-2bit experiments/bonsai/oracle_f32 --decode 32 --warmup 4 --int8 --repeat-probe
```

The library API is `bonsai::repeat_probe::{start, finish}` for a calling-thread
collection interval. The example enables it only after warmup, resetting it per
trial. Synthetic tests verify the four/five threshold, scattered repetition,
bit identity, unchanged inputs, disabled collection, reset and event limits.
Full suite: **501 passed, 17 ignored, zero failures**; see
[test output](results/repeat_probe_tests.txt).

First real-pack run (2026-09-09): **12,288 rows, 313,344 values, zero qualifying
events, zero dropped events** across 32 decode steps, positions 9–40. Generated
IDs match the previous uninstrumented int8 continuation. This narrow sample found
no exact five-occurrence repetitions in raw score rows; it says nothing about
other tensors, approximate repetition or longer contexts. See
[raw output](results/repeat_probe_scores.txt). Its 7.578 tok/s is an instrumented
single run, not evidence of a throughput improvement.

A repetition event is evidence to investigate, not proof of useful compression.
The next evaluation must include encoding metadata, decoding/detection costs and
whether the operation can consume the proposed representation directly. No
encoding selection, compression or sidecar training is implemented here.
