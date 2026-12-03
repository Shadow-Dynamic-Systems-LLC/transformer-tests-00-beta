//! Quick diagnostic: compare intermediate values against Python reference.
//! Run from repo root: cargo run --release --example bitnet_diag
use std::path::Path;
use sds_quantization::bitnet::BitNetConfig;
use sds_quantization::bitnet::BitNetLoader;

fn main() {
    let dir = Path::new(
        "experiments/bitnet-b1.58-2B-4T"
    );
    let cfg = BitNetConfig::from_file(&dir.join("config.json")).unwrap();
    let mut loader = BitNetLoader::open(dir, &cfg).unwrap();

    // BOS embed
    let embed = loader.load_embed_tokens().unwrap();
    let bos = embed.row(128000);
    println!("BOS embed first 5: {:?}", &bos.to_vec()[..5]);
    let norm: f32 = bos.iter().map(|v| v*v).sum::<f32>().sqrt();
    println!("BOS embed norm: {:.4}", norm);

    // Layer 0 weights
    let w = loader.load_layer(0).unwrap();
    println!("input_layernorm first 5: {:?}", &w.input_layernorm.to_vec()[..5]);

    // RMSNorm manually (matches Python's rms = sqrt(mean(x^2) + 1e-5))
    let rms = (bos.iter().map(|v| v*v).sum::<f32>() / bos.len() as f32 + 1e-5).sqrt();
    let normed: Vec<f32> = bos.iter().zip(w.input_layernorm.iter()).map(|(x, s)| x / rms * s).collect();
    println!("After RMSNorm first 5: {:?}", &normed[..5]);
    let norm2: f32 = normed.iter().map(|v| v*v).sum::<f32>().sqrt();
    println!("After RMSNorm norm: {:.4}", norm2);

    // Q row 0 dot product (no ActQuant, matches Python)
    let q_row0 = w.q_proj.row(0);
    let dot: f32 = normed.iter().zip(q_row0.iter()).map(|(a, b)| a * b).sum();
    println!("Q row 0 dot (no ActQuant): {:.6}", dot);

    let q_row1 = w.q_proj.row(1);
    let dot1: f32 = normed.iter().zip(q_row1.iter()).map(|(a, b)| a * b).sum();
    println!("Q row 1 dot (no ActQuant): {:.6}", dot1);
}
