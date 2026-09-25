//! Micro-benchmark for `QuantLinear::matmul` on synthetic bit-planes at Bonsai shapes.
//!
//!   cargo run --release --example bonsai_gemv_bench [-- seq] [--int8] [--membw] [--stream] [--pool] [--full-shapes]
//!
//! Prints ms per call and effective weight bandwidth (planes + scales) so decode
//! `--full-shapes` projects one decode step using every projection's multiplicity.
//! Repeated synthetic weights stay hot in cache; this is not model throughput.

use std::time::Instant;

use ndarray::Array2;
use sds_quantization::bonsai::QuantLinear;

/// Pool dispatch cost: µs per `run` for a trivial job over 80 chunks (`--pool`).
fn pool_overhead() {
    let pool = sds_quantization::bonsai::pool::global();
    let sink = std::sync::atomic::AtomicUsize::new(0);
    for rows in [80usize, 5120] {
        pool.run(rows, 1, &|_, _| {});
        let n = 2000;
        let t0 = Instant::now();
        for _ in 0..n {
            pool.run(rows, 64, &|r0, r1| {
                sink.fetch_add(r1 - r0, std::sync::atomic::Ordering::Relaxed);
            });
        }
        println!(
            "pool: rows={rows} chunk=64: {:.1} us per run",
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}

/// DRAM streaming ceiling: all threads sum a 4 GB buffer in 1 MB jobs (`--membw`).
fn membw() {
    use rayon::prelude::*;
    let buf: Vec<u64> = (0..(4usize << 30) / 8).map(|i| i as u64).collect();
    for _ in 0..3 {
        let t0 = Instant::now();
        let sum: u64 = buf
            .par_chunks(1 << 17)
            .map(|c| c.iter().fold(0u64, |a, &b| a.wrapping_add(b)))
            .reduce(|| 0, |a, b| a.wrapping_add(b));
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "membw: {:.1} GB/s (sum {sum})",
            (buf.len() * 8) as f64 / dt / 1e9
        );
    }
}

/// Streaming-only ceiling of the decode access pattern (`--stream`): the pool reads the
/// packed codes of a real-shape ternary matrix in row chunks (as `matmul_i8` does) and
/// only sums them, for several chunk sizes. Compare with `--int8` GB/s: a kernel far below
/// this is compute-bound; one at it is bandwidth-bound.
fn stream() {
    let pool = sds_quantization::bonsai::pool::global();
    // Several matrices so the working set (~600 MB) defeats the caches like the model does.
    let mats: Vec<QuantLinear> = (0..24)
        .map(|i| synth(17408, 5120, true, 0x1234 + i))
        .collect();
    let bpr = mats[0].codes().len() / mats[0].rows;
    for chunk in [16, 64, 128, 256, 1024] {
        let t0 = Instant::now();
        let mut total = 0u64;
        for m in &mats {
            let codes = m.codes();
            let acc = std::sync::atomic::AtomicU64::new(0);
            pool.run(m.rows, chunk, &|r0, r1| {
                let bytes = &codes[r0 * bpr..r1 * bpr];
                let mut s = [0u64; 4];
                for w in bytes.chunks_exact(32) {
                    for (k, sl) in s.iter_mut().enumerate() {
                        *sl = sl.wrapping_add(u64::from_le_bytes(
                            w[k * 8..k * 8 + 8].try_into().unwrap(),
                        ));
                    }
                }
                acc.fetch_add(
                    s.iter().fold(0, |a, &b| a.wrapping_add(b)),
                    std::sync::atomic::Ordering::Relaxed,
                );
            });
            total = total.wrapping_add(acc.into_inner());
        }
        let dt = t0.elapsed().as_secs_f64();
        let bytes: usize = mats.iter().map(|m| m.codes().len()).sum();
        println!(
            "stream chunk={chunk:>4} rows: {:.1} GB/s over {} MB ({} matrices; sum {total})",
            bytes as f64 / dt / 1e9,
            bytes >> 20,
            mats.len()
        );
    }
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn synth(rows: usize, cols: usize, ternary: bool, seed: u64) -> QuantLinear {
    let group = 128;
    let words = rows * cols / 64;
    let mut st = seed;
    let sign: Vec<u64> = (0..words).map(|_| lcg(&mut st)).collect();
    // OR of two pseudorandom words gives approximately 75% nonzero lanes.
    let nonzero = ternary.then(|| (0..words).map(|_| lcg(&mut st) | lcg(&mut st)).collect());
    let scales: Vec<f32> = (0..rows * cols / group)
        .map(|_| 0.01 + (lcg(&mut st) % 1000) as f32 * 1e-5)
        .collect();
    QuantLinear::from_planes(rows, cols, group, sign, nonzero, scales)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--int8") {
        sds_quantization::bonsai::set_int8_activations(true);
    }
    if args.iter().any(|a| a == "--membw") {
        return membw();
    }
    if args.iter().any(|a| a == "--pool") {
        return pool_overhead();
    }
    if args.iter().any(|a| a == "--stream") {
        return stream();
    }
    let seq: usize = args.iter().find_map(|a| a.parse().ok()).unwrap_or(1);
    assert!(seq > 0, "seq must be positive");
    let full = args.iter().any(|a| a == "--full-shapes");
    // (output rows, input columns, calls per full 64-layer decode step).
    let shapes = [
        (5120, 5120, 0),
        (17408, 5120, 128),
        (5120, 17408, 64),
        (10240, 5120, 48),
        (6144, 5120, 48),
        (48, 5120, 96),
        (12288, 5120, 16),
        (1024, 5120, 32),
        (5120, 6144, 64),
        (248320, 5120, 1),
    ];
    println!(
        "threads={} int8={} full_shapes={full} iterations=100",
        rayon::current_num_threads(),
        sds_quantization::bonsai::int8_activations()
    );
    for ternary in [true, false] {
        let mut projected = 0.0;
        for &(rows, cols, count) in &shapes[..if full { shapes.len() } else { 3 }] {
            let q = synth(rows, cols, ternary, 7);
            let x =
                Array2::from_shape_fn((seq, cols), |(s, c)| ((c * 7 + s) % 13) as f32 * 0.1 - 0.6);
            let y = q.matmul(&x);
            let n = 100;
            let t0 = Instant::now();
            let mut sink = 0f32;
            for _ in 0..n {
                sink += std::hint::black_box(q.matmul(std::hint::black_box(&x)))[[0, 0]];
            }
            let dt = t0.elapsed().as_secs_f64() / n as f64;
            projected += dt * count as f64;
            let planes = rows * cols / 8 * if ternary { 2 } else { 1 };
            let bytes = planes + rows * cols / 128 * 4;
            println!(
                "{} {rows:>6}x{cols:<6} seq={seq}: {:8.3} ms  {:6.1} GB/s  (y00={:.4}, chk={:.3})",
                if ternary { "ternary" } else { "binary " },
                dt * 1e3,
                bytes as f64 / dt / 1e9,
                y[[0, 0]],
                sink
            );
        }
        if full {
            println!(
                "{} projection: {:.3} ms/step, {:.3} tok/s (matmuls only)",
                if ternary { "ternary" } else { "binary" },
                projected * 1e3,
                seq as f64 / projected
            );
        }
    }
}
