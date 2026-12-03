//! BitNet diagnostic: full forward pass, inspect final logit distribution.
//! cargo run --release --example bitnet_debug2

use std::path::Path;
use sds_quantization::bitnet::BitNetModel;

fn main() {
    let dir = Path::new(
        "experiments/\
         bitnet-b1.58-2B-4T",
    );
    println!("Loading model...");
    let model = BitNetModel::load(dir).unwrap();

    // Prompt: "The capital of France is"
    let prompt_ids: Vec<u32> = vec![128000, 791, 6864, 315, 9822, 374];

    println!("Running forward pass...");
    let logits = model.forward(&prompt_ids);
    let seq_len = prompt_ids.len();

    // Last-position logit stats
    let last = logits.row(seq_len - 1);
    let last_vec: Vec<f32> = last.iter().cloned().collect();

    let max_logit = last_vec.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min_logit = last_vec.iter().cloned().fold(f32::INFINITY, f32::min);
    let mean = last_vec.iter().sum::<f32>() / last_vec.len() as f32;
    let std = (last_vec.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / last_vec.len() as f32).sqrt();

    println!("\nLast-position logit stats:");
    println!("  min={:.3}, max={:.3}, mean={:.3}, std={:.3}", min_logit, max_logit, mean, std);

    // Top 20 predicted tokens
    let mut top20: Vec<(usize, f32)> = last_vec.iter().cloned().enumerate().collect();
    top20.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
    println!("\nTop 20 token IDs (id, logit):");
    for (id, logit) in &top20[..20] {
        println!("  token={:6}, logit={:.4}", id, logit);
    }

    // Check softmax probabilities at top
    let max_l = top20[0].1;
    let sum_exp: f32 = last_vec.iter().map(|&v| (v - max_l).exp()).sum();
    println!("\nTop 5 softmax probs:");
    for (id, logit) in &top20[..5] {
        let p = (logit - max_l).exp() / sum_exp;
        println!("  token={:6}, p={:.6}", id, p);
    }

    // Also check token 12366 (" Paris")
    println!("\n' Paris' (token 12366) logit: {:.4}", last_vec[12366]);
    println!("' Paris' rank: {}", top20.iter().position(|(id, _)| *id == 12366).unwrap_or(999999) + 1);
}
