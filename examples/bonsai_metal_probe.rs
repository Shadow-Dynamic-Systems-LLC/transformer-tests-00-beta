//! Whole-token Metal decode (M2) parity and throughput:
//!
//!   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
//!   cargo run --release --example bonsai_metal_probe -- PACK_DIR ORACLE_DIR [--decode N] [--max-kv N]
//!
//! Feeds the oracle's prompt tokens one at a time through `GpuDecoder::step` from empty
//! state, compares every layer output and the logits of each token against the mlx dumps,
//! then (with `--decode N`) greedy-decodes N tokens on the GPU and on the CPU f32 path and
//! reports tok/s and whether the token streams agree.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sds_quantization::bonsai::metal_decode::GpuDecoder;
use sds_quantization::bonsai::BonsaiModel;

fn load_f32(dir: &Path, name: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    )
}

/// Relative Frobenius error, max abs error and cosine of `ours` vs `reference`.
fn compare(ours: &[f32], reference: &[f32]) -> (f64, f64, f64) {
    let (mut e2, mut r2, mut o2, mut dot, mut max) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (a, b) in ours.iter().zip(reference) {
        let (a, b) = (*a as f64, *b as f64);
        e2 += (a - b) * (a - b);
        r2 += b * b;
        o2 += a * a;
        dot += a * b;
        max = max.max((a - b).abs());
    }
    ((e2 / r2).sqrt(), max, dot / (o2.sqrt() * r2.sqrt()))
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack = PathBuf::from(
        args.first()
            .ok_or("usage: bonsai_metal_probe PACK ORACLE [--decode N] [--max-kv N]")?,
    );
    let oracle = PathBuf::from(args.get(1).ok_or("missing ORACLE_DIR")?);
    let mut decode = 0usize;
    let mut max_kv = 1024usize;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--decode" => {
                decode = args.get(i + 1).ok_or("missing --decode value")?.parse()?;
                i += 2;
            }
            "--max-kv" => {
                max_kv = args.get(i + 1).ok_or("missing --max-kv value")?.parse()?;
                i += 2;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let tokens: Vec<u32> = std::env::var("BONSAI_TOKENS")
        .unwrap_or_else(|_| "785,6722,315,9622,374".into())
        .split(',')
        .map(|t| t.trim().parse().unwrap())
        .collect();
    let t0 = Instant::now();
    let model = BonsaiModel::load(&pack, None)?;
    println!(
        "loaded {} layers in {:.1}s",
        model.layers.len(),
        t0.elapsed().as_secs_f64()
    );
    let t0 = Instant::now();
    let mut gpu = GpuDecoder::new(&model, max_kv)?;
    println!(
        "GPU decoder on {} in {:.1}s ({:.2} GB packed weights per token)",
        gpu.device_name(),
        t0.elapsed().as_secs_f64(),
        gpu.weight_bytes() as f64 / 1e9
    );
    let shapes: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(oracle.join("shapes.json"))?)?;
    let hidden = model.config.hidden_size;
    let n_layers = model.layers.len();
    let vocab = model.config.vocab_size;
    let layer_ref: Vec<Vec<f32>> = (0..n_layers)
        .map(|l| load_f32(&oracle, &format!("layer_{l:02}")).expect("oracle layer dump"))
        .collect();
    let logits_ref = load_f32(&oracle, "logits").expect("oracle logits");
    let mut worst_layer = (0f64, 0usize, 0usize);
    let mut last_logits = Vec::new();
    for (t, &tok) in tokens.iter().enumerate() {
        let t0 = Instant::now();
        let logits = gpu.step(tok)?.to_vec();
        let dt = t0.elapsed().as_secs_f64();
        let outs = gpu.layer_outputs().to_vec();
        for l in 0..n_layers {
            let (rel, _, _) = compare(
                &outs[l * hidden..(l + 1) * hidden],
                &layer_ref[l][t * hidden..(t + 1) * hidden],
            );
            if rel > worst_layer.0 {
                worst_layer = (rel, t, l);
            }
        }
        let (rel, max, cos) = compare(&logits, &logits_ref[t * vocab..(t + 1) * vocab]);
        let (l0, _, _) = compare(&outs[..hidden], &layer_ref[0][t * hidden..(t + 1) * hidden]);
        let (l63, _, _) = compare(
            &outs[(n_layers - 1) * hidden..],
            &layer_ref[n_layers - 1][t * hidden..(t + 1) * hidden],
        );
        println!(
            "token {t} ({tok:>6}) {:6.1} ms: layer_00 {l0:.2e}  layer_{:02} {l63:.2e}  logits rel {rel:.2e} max {max:.2e} cos {cos:.6}  argmax {}",
            dt * 1e3,
            n_layers - 1,
            argmax(&logits)
        );
        last_logits = logits;
    }
    println!(
        "worst layer rel_fro {:.2e} at token {} layer {}",
        worst_layer.0, worst_layer.1, worst_layer.2
    );
    if let Some(top) = shapes.get("top5_last").and_then(|v| v.as_array()) {
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.sort_by(|&a, &b| last_logits[b].partial_cmp(&last_logits[a]).unwrap());
        println!("top5 ours={:?} oracle={top:?}", &idx[..5]);
    }
    if decode > 0 {
        // GPU greedy decode from the prompt state; warm up the GPU clocks first.
        let mut next = argmax(&last_logits);
        let mut gpu_tokens = Vec::with_capacity(decode);
        let warm = 4.min(decode);
        let mut t_start = Instant::now();
        for s in 0..decode {
            if s == warm {
                t_start = Instant::now();
            }
            let logits = gpu.step(next)?;
            next = argmax(logits);
            gpu_tokens.push(next);
        }
        let timed = decode - warm;
        let dt = t_start.elapsed().as_secs_f64();
        println!(
            "GPU decode {timed} steps: {:.3} s = {:.2} tok/s ({:.1} ms/token, {:.0} GB/s of weights)",
            dt,
            timed as f64 / dt,
            dt * 1e3 / timed as f64,
            gpu.weight_bytes() as f64 * timed as f64 / dt / 1e9
        );
        // CPU f32 reference stream.
        let mut state = model.new_state();
        let logits = model.forward_logits(&tokens, &mut state)?;
        let mut next = argmax(logits.row(tokens.len() - 1).as_slice().unwrap());
        let mut cpu_tokens = Vec::with_capacity(decode);
        let t0 = Instant::now();
        for _ in 0..decode {
            let logits = model.forward_logits(&[next], &mut state)?;
            next = argmax(logits.row(0).as_slice().unwrap());
            cpu_tokens.push(next);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "CPU f32 decode {decode} steps: {:.2} tok/s",
            decode as f64 / dt
        );
        let agree = gpu_tokens
            .iter()
            .zip(&cpu_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "gpu tokens {gpu_tokens:?}\ncpu tokens {cpu_tokens:?}\nagree on first {agree}/{decode}"
        );
    }
    Ok(())
}
