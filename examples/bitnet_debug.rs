//! BitNet diagnostic: run 1-2 forward passes and inspect intermediate values.
//!
//! cargo run --release --example bitnet_debug

use std::path::Path;
use sds_quantization::bitnet::{BitNetConfig, BitNetLoader, BitNetBlock};
use ndarray::Array2;

fn main() {
    let dir = Path::new(
        "experiments/\
         bitnet-b1.58-2B-4T",
    );
    let cfg = BitNetConfig::from_file(&dir.join("config.json")).unwrap();
    let mut loader = BitNetLoader::open(dir, &cfg).unwrap();

    // Load layer 0 weights
    let w0 = loader.load_layer(0).unwrap();
    let embed = loader.load_embed_tokens().unwrap();

    // Prompt: [128000, 791, 6864, 315, 9822, 374]
    let prompt_ids: Vec<u32> = vec![128000, 791, 6864, 315, 9822, 374];
    let seq_len = prompt_ids.len();
    let hidden = cfg.hidden_size;

    // Build embedded input
    let mut x = Array2::<f32>::zeros((seq_len, hidden));
    for (i, &tid) in prompt_ids.iter().enumerate() {
        x.row_mut(i).assign(&embed.row(tid as usize));
    }

    println!("=== Embedding stats ===");
    let embed_norms: Vec<f32> = (0..seq_len)
        .map(|i| x.row(i).iter().map(|v| v*v).sum::<f32>().sqrt())
        .collect();
    println!("  embed norms: {:?}", embed_norms.iter().map(|v| format!("{:.3}", v)).collect::<Vec<_>>());

    // Weight spot check
    println!("\n=== q_proj weight stats ===");
    let q_vals: Vec<f32> = w0.q_proj.iter().cloned().collect();
    let n_pos = q_vals.iter().filter(|&&v| v > 0.001).count();
    let n_neg = q_vals.iter().filter(|&&v| v < -0.001).count();
    let n_zer = q_vals.iter().filter(|&&v| v.abs() <= 0.001).count();
    let total = q_vals.len();
    println!("  +scale: {} ({:.1}%), -scale: {} ({:.1}%), zero: {} ({:.1}%)",
        n_pos, 100.0*n_pos as f32/total as f32,
        n_neg, 100.0*n_neg as f32/total as f32,
        n_zer, 100.0*n_zer as f32/total as f32);
    let scale = q_vals.iter().cloned().fold(0.0f32, f32::max);
    println!("  scale value: {:.6}", scale);

    // Run a forward pass through layer 0
    let block = BitNetBlock::from_weights(w0, &cfg);
    let positions: Vec<usize> = (0..seq_len).collect();
    let out = block.forward(&x, &positions);

    println!("\n=== Layer 0 output stats ===");
    let out_norms: Vec<f32> = (0..seq_len)
        .map(|i| out.row(i).iter().map(|v| v*v).sum::<f32>().sqrt())
        .collect();
    println!("  output norms: {:?}", out_norms.iter().map(|v| format!("{:.3}", v)).collect::<Vec<_>>());
    let is_finite = out.iter().all(|v| v.is_finite());
    println!("  all finite: {}", is_finite);

    // Check logit distribution for last position
    let final_norm_w = loader.load_final_norm().unwrap();
    use sds_quantization::norms::RMSNorm;
    let final_norm = RMSNorm::new(final_norm_w, cfg.rms_norm_eps);
    let out_normed = final_norm.forward(&out);
    let last_hidden = out_normed.row(seq_len - 1);
    let logits_last: Vec<f32> = embed.dot(&last_hidden.t()).to_vec();

    println!("\n=== Logits at last position (layer-0-only, not full model) ===");
    let mut top10: Vec<(usize, f32)> = logits_last.iter().cloned().enumerate().collect();
    top10.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
    println!("  Top 10 token IDs: {:?}", &top10[..10]);
    println!("  logit range: min={:.3}, max={:.3}",
        logits_last.iter().cloned().fold(f32::INFINITY, f32::min),
        logits_last.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
}
