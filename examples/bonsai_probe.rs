//! Compare the Rust Bonsai forward against mlx-lm reference activations.
//!
//!   cargo run --release --example bonsai_probe -- PACK_DIR ORACLE_DIR [n_layers] [--decode N] [--int8]
//!
//! ORACLE_DIR comes from experiments/08_bonsai_weight_study/dump_oracle.py (raw f32 dumps +
//! shapes.json). With all layers loaded, also compares logits and, with
//! `--decode N`, times N greedy decode steps (tok/s).

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ndarray::Array2;
use sds_quantization::bonsai::BonsaiModel;

fn load_f32(dir: &Path, name: &str, shape: &[usize]) -> Option<Array2<f32>> {
    let bytes = fs::read(dir.join(format!("{name}.f32"))).ok()?;
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Array2::from_shape_vec((shape[0], shape[1]), v).ok()
}

fn compare(name: &str, ours: &Array2<f32>, reference: &Array2<f32>) {
    let mut max_abs = 0f32;
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(reference.iter()) {
        max_abs = max_abs.max((a - b).abs());
        num += ((a - b) * (a - b)) as f64;
        den += (b * b) as f64;
    }
    let last = ours.nrows() - 1;
    let (a, b) = (ours.row(last), reference.row(last));
    let cos = a.dot(&b) / (a.dot(&a).sqrt() * b.dot(&b).sqrt());
    let per_tok: Vec<String> = (0..ours.nrows())
        .map(|t| {
            let (a, b) = (ours.row(t), reference.row(t));
            let d = &a - &b;
            format!("{:.1e}", d.dot(&d).sqrt() / b.dot(&b).sqrt())
        })
        .collect();
    println!(
        "{name:<12} rel_fro_err={:.4e} max_abs={:.3e} cos(last)={:.6} ref_rms={:.3e} per_tok=[{}]",
        (num / den).sqrt(),
        max_abs,
        cos,
        (den / reference.len() as f64).sqrt(),
        per_tok.join(" ")
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack = PathBuf::from(
        args.first()
            .ok_or("usage: bonsai_probe PACK ORACLE [n_layers] [--decode N] [--int8]")?,
    );
    let oracle = PathBuf::from(args.get(1).ok_or("missing ORACLE_DIR")?);
    let mut n_layers: Option<usize> = None;
    let mut decode = 0usize;
    let mut trace = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--decode" => {
                decode = args[i + 1].parse()?;
                i += 2;
            }
            "--int8" => {
                sds_quantization::bonsai::set_int8_activations(true);
                i += 1;
            }
            "--trace" => {
                trace = true;
                n_layers = Some(1);
                i += 1;
            }
            other => {
                n_layers = Some(other.parse()?);
                i += 1;
            }
        }
    }
    let shapes: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(oracle.join("shapes.json"))?)?;
    let shape = |k: &str| -> Option<Vec<usize>> {
        shapes
            .get(k)?
            .as_array()
            .map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect())
    };
    // Token ids are not stored in shapes.json; the oracle was dumped with these.
    let tokens: Vec<u32> = std::env::var("BONSAI_TOKENS")
        .unwrap_or_else(|_| "785,6722,315,9622,374".into())
        .split(',')
        .map(|t| t.trim().parse().unwrap())
        .collect();

    let t0 = Instant::now();
    let model = BonsaiModel::load(&pack, n_layers)?;
    println!(
        "loaded {} layers ({} bits, group {}) in {:.1}s",
        model.layers.len(),
        model.config.quant.bits,
        model.config.quant.group_size,
        t0.elapsed().as_secs_f32()
    );

    let embed = model.embed(&tokens);
    if let Some(sh) = shape("embed") {
        compare("embed", &embed, &load_f32(&oracle, "embed", &sh).unwrap());
    }
    let mut state = model.new_state();
    let mut outs = Vec::new();
    let t1 = Instant::now();
    let mut tr = Vec::new();
    let h = model.forward_hidden(
        &tokens,
        &mut state,
        Some(&mut outs),
        if trace { Some(&mut tr) } else { None },
    );
    if trace {
        let tshapes: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(oracle.join("trace_shapes.json"))?)?;
        for (name, ours) in &tr {
            let sh: Vec<usize> = tshapes[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            match load_f32(&oracle, &format!("trace_{name}"), &sh) {
                Some(reference) => compare(name, ours, &reference),
                None => println!("{name}: no oracle trace"),
            }
        }
        return Ok(());
    }
    println!(
        "prefill {} tokens through {} layers: {:.2}s",
        tokens.len(),
        model.layers.len(),
        t1.elapsed().as_secs_f32()
    );
    for (i, out) in outs.iter().enumerate() {
        let name = format!("layer_{i:02}");
        if let Some(sh) = shape(&name) {
            compare(&name, out, &load_f32(&oracle, &name, &sh).unwrap());
        }
    }
    if let Some(lm_head) = &model.lm_head {
        let hn = {
            let mut s2 = model.new_state();
            model.forward_final_norm(&tokens, &mut s2)
        };
        if let Some(sh) = shape("final_norm") {
            compare(
                "final_norm",
                &hn,
                &load_f32(&oracle, "final_norm", &sh).unwrap(),
            );
        }
        let logits = lm_head.matmul(&hn);
        if let Some(sh) = shape("logits") {
            compare(
                "logits",
                &logits,
                &load_f32(&oracle, "logits", &sh).unwrap(),
            );
        }
        let last = logits.row(logits.nrows() - 1);
        let mut idx: Vec<usize> = (0..last.len()).collect();
        idx.sort_by(|&a, &b| last[b].total_cmp(&last[a]));
        println!(
            "top5 ours={:?} oracle={}",
            &idx[..5],
            shapes
                .get("top5_last")
                .map(|v| v.to_string())
                .unwrap_or_default()
        );
        if decode > 0 {
            let mut next = idx[0] as u32;
            let mut generated = vec![next];
            let t2 = Instant::now();
            for _ in 0..decode {
                let l = model.forward_logits(&[next], &mut state)?;
                let row = l.row(0);
                next = (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .unwrap() as u32;
                generated.push(next);
            }
            let dt = t2.elapsed().as_secs_f32();
            println!(
                "decode {decode} tokens: {:.2}s = {:.3} tok/s; tokens={generated:?}",
                dt,
                decode as f32 / dt
            );
        }
    }
    let _ = h;
    Ok(())
}
