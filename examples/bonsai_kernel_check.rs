//! Exact-reference check of `QuantLinear::matmul` (f32) and `matmul_i8` on real layer-0
//! weights: `cargo run --release --example bonsai_kernel_check -- PACK_DIR`.

use ndarray::Array2;
use sds_quantization::bonsai::{BonsaiModel, Mixer, QuantLinear};

fn check(name: &str, q: &QuantLinear, seq: usize) {
    let (rows, cols, group) = (q.rows, q.cols, q.group);
    let groups = cols / group;
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let x = Array2::from_shape_fn((seq, cols), |_| rnd() * (1.0 + 4.0 * rnd().abs()));
    // The reference sees what the kernels see: the rotated activations (Bonsai 2 packs).
    let rot = q.hadamard().map(|h| h.forward_rows(x.as_slice().unwrap()));
    let xs = rot.as_deref().unwrap_or_else(|| x.as_slice().unwrap());
    let y = q.matmul(&x);
    let y8 = q.matmul_i8(xs, seq);
    let (mut e32, mut e8, mut n32, mut n8) = (0f64, 0f64, 0f64, 0f64);
    for r in 0..rows {
        let w = q.row(r);
        for s in 0..seq {
            let xr = &xs[s * cols..(s + 1) * cols];
            let dense: f64 = w.iter().zip(xr).map(|(a, b)| *a as f64 * *b as f64).sum();
            e32 += (y[[s, r]] as f64 - dense).powi(2);
            n32 += dense * dense;
            let mut expect = 0f64;
            for g in 0..groups {
                let xg = &xr[g * group..(g + 1) * group];
                let m = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                let sc = w[g * group..(g + 1) * group]
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()));
                let isum: i64 = xg
                    .iter()
                    .enumerate()
                    .map(|(c, v)| {
                        let t = (w[g * group + c] / sc.max(1e-30)).round() as i64;
                        t * (v * inv).round() as i64
                    })
                    .sum();
                expect += isum as f64 * (sc * (m / 127.0)) as f64;
            }
            e8 += (y8[[s, r]] as f64 - expect).powi(2);
            n8 += expect * expect;
        }
    }
    println!(
        "{name:14} {rows:>6}x{cols:<6} seq={seq}: f32 rel_fro {:.2e}   int8-vs-integer rel_fro {:.2e}",
        (e32 / n32).sqrt(),
        (e8 / n8).sqrt()
    );
}

fn main() {
    let dir = std::env::args().nth(1).expect("PACK_DIR");
    let model = BonsaiModel::load(std::path::Path::new(&dir), Some(1)).expect("load");
    let layer = &model.layers[0];
    let Mixer::Gdn(l) = &layer.mixer else {
        panic!("layer 0 is not GDN")
    };
    for seq in [1, 5] {
        check("in_proj_qkv", &l.in_proj_qkv, seq);
        if let Some(q) = l.in_proj_b.as_quant() {
            check("in_proj_b", q, seq);
        }
        check("out_proj", &l.out_proj, seq);
        check("down_proj", &layer.down_proj, seq);
    }
}
