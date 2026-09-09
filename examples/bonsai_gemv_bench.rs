//! Micro-benchmark for `QuantLinear::matmul` on synthetic bit-planes at Bonsai shapes.
//!
//!   cargo run --release --example bonsai_gemv_bench [-- seq] [--int8]
//!
//! Prints ms per call and effective weight bandwidth (planes + scales) so decode
//! tok/s can be projected without the 194 s model load.

use std::time::Instant;

use ndarray::Array2;
use sds_quantization::bonsai::QuantLinear;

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
    // ~2/3 of lanes non-zero, like the ternary pack.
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
    let seq: usize = args.iter().find_map(|a| a.parse().ok()).unwrap_or(1);
    let shapes = [(5120, 5120), (17408, 5120), (5120, 17408)];
    for ternary in [true, false] {
        for &(rows, cols) in &shapes {
            let q = synth(rows, cols, ternary, 7);
            let x =
                Array2::from_shape_fn((seq, cols), |(s, c)| ((c * 7 + s) % 13) as f32 * 0.1 - 0.6);
            let y = q.matmul(&x);
            let n = 20;
            let t0 = Instant::now();
            let mut sink = 0f32;
            for _ in 0..n {
                sink += q.matmul(&x)[[0, 0]];
            }
            let dt = t0.elapsed().as_secs_f64() / n as f64;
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
    }
}
