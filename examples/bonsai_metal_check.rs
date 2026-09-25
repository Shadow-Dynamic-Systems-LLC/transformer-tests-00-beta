//! M1 parity + throughput: GPU matvec vs the CPU f32 path on real layer-0 weights.
//!
//!   cargo run --release --example bonsai_metal_check -- PACK_DIR

use std::time::Instant;

use ndarray::Array2;
use sds_quantization::bonsai::metal_gemv::MetalCtx;
use sds_quantization::bonsai::{BonsaiModel, Mixer, QuantLinear};

fn check(ctx: &MetalCtx, name: &str, q: &QuantLinear, n: usize) {
    let (rows, cols) = (q.rows, q.cols);
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let x = Array2::from_shape_fn((n, cols), |_| rnd() * (1.0 + 4.0 * rnd().abs()));
    let y_cpu = q.matmul(&x);
    // The GPU kernel takes pre-rotated activations (Bonsai 2 packs); `matmul` rotates itself.
    let rot = q.hadamard().map(|h| h.forward_rows(x.as_slice().unwrap()));
    let xs = rot.as_deref().unwrap_or_else(|| x.as_slice().unwrap());
    let w = ctx.upload(q);
    let y_gpu = ctx.matvec(&w, xs, n, 1);
    let (mut e, mut nrm) = (0f64, 0f64);
    for s in 0..n {
        for r in 0..rows {
            let d = y_gpu[s * rows + r] as f64 - y_cpu[[s, r]] as f64;
            e += d * d;
            nrm += (y_cpu[[s, r]] as f64).powi(2);
        }
    }
    // Throughput: warm up, then 50 dispatches in one command buffer vs one per call.
    ctx.matvec(&w, xs, n, 10);
    let reps = 50;
    let t = Instant::now();
    ctx.matvec(&w, xs, n, reps);
    let per_call = t.elapsed().as_secs_f64() / reps as f64;
    let t = Instant::now();
    for _ in 0..5 {
        ctx.matvec(&w, xs, n, 1);
    }
    let single = t.elapsed().as_secs_f64() / 5.0;
    println!(
        "{name:12} {rows:>6}x{cols:<6} n={n}: rel_fro {:.2e}  {:7.1} us/matvec batched ({:5.0} GB/s), {:7.1} us single (incl. sync)",
        (e / nrm).sqrt(),
        per_call * 1e6,
        w.weight_bytes() as f64 / per_call / 1e9,
        single * 1e6
    );
}

fn main() {
    let dir = std::env::args().nth(1).expect("PACK_DIR");
    let ctx = MetalCtx::new().expect("metal");
    println!("device: {}", ctx.device_name());
    let model = BonsaiModel::load(std::path::Path::new(&dir), Some(1)).expect("load");
    let layer = &model.layers[0];
    let Mixer::Gdn(l) = &layer.mixer else {
        panic!("layer 0 is not GDN")
    };
    // GPU clocks ramp over tens of ms: ~50 ms of dispatches before timing anything.
    {
        let w = ctx.upload(&layer.down_proj);
        let x = vec![0.5f32; layer.down_proj.cols];
        ctx.matvec(&w, &x, 1, 400);
    }
    for n in [1, 4] {
        check(&ctx, "in_proj_qkv", &l.in_proj_qkv, n);
        if let Some(q) = l.in_proj_b.as_quant() {
            check(&ctx, "in_proj_b", q, n);
        }
        check(&ctx, "out_proj", &l.out_proj, n);
        check(&ctx, "down_proj", &layer.down_proj, n);
    }
}
