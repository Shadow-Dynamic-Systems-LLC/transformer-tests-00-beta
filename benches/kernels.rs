//! Benchmarks for SIMD kernel performance
//!
//! Measures speedup of AVX2 kernels vs scalar baseline.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use sds_quantization::kernels::{
    scalar::ScalarKernels,
    traits::{DotProductI32, MaxAbsReduce, GemmI32, QuantizeKernel},
    Dispatch,
};

/// Benchmark max_abs_f32 kernel
fn bench_max_abs(c: &mut Criterion) {
    let mut group = c.benchmark_group("max_abs_f32");

    for size in [64, 256, 1024, 4096, 16384].iter() {
        let data: Vec<f32> = (0..*size).map(|i| (i as f32 * 0.1).sin()).collect();
        group.throughput(Throughput::Elements(*size as u64));

        group.bench_with_input(BenchmarkId::new("scalar", size), &data, |b, data| {
            b.iter(|| ScalarKernels::max_abs_f32(black_box(data)))
        });

        group.bench_with_input(BenchmarkId::new("dispatch", size), &data, |b, data| {
            b.iter(|| Dispatch::max_abs_f32(black_box(data)))
        });
    }

    group.finish();
}

/// Benchmark dot_i32 kernel
fn bench_dot_i32(c: &mut Criterion) {
    let mut group = c.benchmark_group("dot_i32");

    for size in [64, 128, 256, 512, 1024].iter() {
        // Typical attention head dimensions
        let a: Vec<i32> = (0..*size).map(|i| (i % 127) as i32 - 64).collect();
        let b: Vec<i32> = (0..*size).map(|i| ((i * 7) % 127) as i32 - 64).collect();
        group.throughput(Throughput::Elements(*size as u64));

        group.bench_with_input(BenchmarkId::new("scalar", size), size, |bench, _| {
            bench.iter(|| ScalarKernels::dot_i32(black_box(&a), black_box(&b)))
        });

        group.bench_with_input(BenchmarkId::new("dispatch", size), size, |bench, _| {
            bench.iter(|| Dispatch::dot_i32(black_box(&a), black_box(&b)))
        });
    }

    group.finish();
}

/// Benchmark gemv_i32 kernel (matrix-vector multiply)
fn bench_gemv(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemv_i32");

    // Test typical transformer dimensions
    for (in_f, out_f) in [(768, 768), (768, 3072), (3072, 768)].iter() {
        let x: Vec<i32> = (0..*in_f).map(|i| (i % 127) as i32 - 64).collect();
        let weights: Vec<i32> = (0..(*in_f * *out_f))
            .map(|i| (i % 127) as i32 - 64)
            .collect();
        let mut out_scalar = vec![0i32; *out_f];
        let mut out_dispatch = vec![0i32; *out_f];

        let label = format!("{}x{}", in_f, out_f);
        group.throughput(Throughput::Elements((*in_f * *out_f) as u64));

        group.bench_with_input(BenchmarkId::new("scalar", &label), &label, |bench, _| {
            bench.iter(|| {
                ScalarKernels::gemv_i32(
                    black_box(&x),
                    black_box(&weights),
                    black_box(&mut out_scalar),
                    *in_f,
                    *out_f,
                )
            })
        });

        group.bench_with_input(BenchmarkId::new("dispatch", &label), &label, |bench, _| {
            bench.iter(|| {
                Dispatch::gemv_i32(
                    black_box(&x),
                    black_box(&weights),
                    black_box(&mut out_dispatch),
                    *in_f,
                    *out_f,
                )
            })
        });
    }

    group.finish();
}

/// Benchmark quantize kernel
fn bench_quantize(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantize_f32_to_i32");

    for size in [256, 1024, 4096, 16384].iter() {
        let data: Vec<f32> = (0..*size).map(|i| (i as f32 * 0.01).sin() * 100.0).collect();
        let mut out_scalar = vec![0i32; *size];
        let mut out_dispatch = vec![0i32; *size];
        let scale = 0.5f32;
        let qmax = 127i32;

        group.throughput(Throughput::Elements(*size as u64));

        group.bench_with_input(BenchmarkId::new("scalar", size), size, |bench, _| {
            bench.iter(|| {
                ScalarKernels::quantize_f32_to_i32(
                    black_box(&data),
                    black_box(&mut out_scalar),
                    black_box(scale),
                    black_box(qmax),
                )
            })
        });

        group.bench_with_input(BenchmarkId::new("dispatch", size), size, |bench, _| {
            bench.iter(|| {
                Dispatch::quantize_f32_to_i32(
                    black_box(&data),
                    black_box(&mut out_dispatch),
                    black_box(scale),
                    black_box(qmax),
                )
            })
        });
    }

    group.finish();
}

/// Benchmark attention score computation (realistic workload)
fn bench_attention_scores(c: &mut Criterion) {
    let mut group = c.benchmark_group("attention_qk_scores");

    // GPT-2 small: 12 heads, 64 d_head
    let d_head = 64;
    for seq_len in [128, 256, 512].iter() {
        // Simulate Q and K for one head
        let q: Vec<i32> = (0..(*seq_len * d_head))
            .map(|i| (i % 127) as i32 - 64)
            .collect();
        let k: Vec<i32> = (0..(*seq_len * d_head))
            .map(|i| ((i * 7) % 127) as i32 - 64)
            .collect();

        let label = format!("seq{}_d{}", seq_len, d_head);
        group.throughput(Throughput::Elements((*seq_len * *seq_len) as u64));

        // Scalar: compute all Q@K^T scores
        group.bench_with_input(BenchmarkId::new("scalar", &label), &label, |bench, _| {
            bench.iter(|| {
                let mut scores = vec![0i32; *seq_len * *seq_len];
                for i in 0..*seq_len {
                    for j in 0..*seq_len {
                        let q_row = &q[i * d_head..(i + 1) * d_head];
                        let k_row = &k[j * d_head..(j + 1) * d_head];
                        scores[i * *seq_len + j] = ScalarKernels::dot_i32(q_row, k_row);
                    }
                }
                black_box(scores)
            })
        });

        // Dispatch (SIMD when available)
        group.bench_with_input(BenchmarkId::new("dispatch", &label), &label, |bench, _| {
            bench.iter(|| {
                let mut scores = vec![0i32; *seq_len * *seq_len];
                for i in 0..*seq_len {
                    for j in 0..*seq_len {
                        let q_row = &q[i * d_head..(i + 1) * d_head];
                        let k_row = &k[j * d_head..(j + 1) * d_head];
                        scores[i * *seq_len + j] = Dispatch::dot_i32(q_row, k_row);
                    }
                }
                black_box(scores)
            })
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_max_abs,
    bench_dot_i32,
    bench_gemv,
    bench_quantize,
    bench_attention_scores,
);

criterion_main!(benches);
