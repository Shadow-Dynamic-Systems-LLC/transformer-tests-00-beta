//! BitNet B1.58 smoke test: open the model directory, inspect the header,
//! load one layer, and verify shapes.
//!
//! Run with:
//!   cargo run --release --example bitnet_probe

use std::path::Path;
use sds_quantization::bitnet::{BitNetConfig, BitNetLoader};

fn main() {
    let dir = Path::new(
        "experiments/\
         bitnet-b1.58-2B-4T",
    );

    println!("Opening BitNet model at: {}", dir.display());

    let cfg = match BitNetConfig::from_file(&dir.join("config.json")) {
        Ok(c) => c,
        Err(e) => { eprintln!("ERROR reading config: {}", e); std::process::exit(1); }
    };

    println!(
        "Config: {} layers, hidden={}, {} Q-heads / {} KV-heads, head_dim={}, \
         intermediate={}, vocab={}",
        cfg.num_hidden_layers, cfg.hidden_size,
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
        cfg.intermediate_size, cfg.vocab_size
    );
    println!("  rope_theta={}, max_pos={}", cfg.rope_theta, cfg.max_position_embeddings);

    let mut loader = match BitNetLoader::open(dir, &cfg) {
        Ok(l) => l,
        Err(e) => { eprintln!("ERROR opening loader: {}", e); std::process::exit(1); }
    };

    println!("Total tensors in file: {}", loader.n_tensors());

    // Load and inspect layer 0
    println!("\n--- Layer 0 ---");
    match loader.load_layer(0) {
        Err(e) => eprintln!("  load_layer(0) failed: {}", e),
        Ok(w) => {
            println!("  q_proj:         {:?}", w.q_proj.dim());
            println!("  k_proj:         {:?}", w.k_proj.dim());
            println!("  v_proj:         {:?}", w.v_proj.dim());
            println!("  o_proj:         {:?}", w.o_proj.dim());
            println!("  attn_sub_norm:  len={}", w.attn_sub_norm.len());
            println!("  gate_proj:      {:?}", w.gate_proj.dim());
            println!("  up_proj:        {:?}", w.up_proj.dim());
            println!("  down_proj:      {:?}", w.down_proj.dim());
            println!("  ffn_sub_norm:   len={}", w.ffn_sub_norm.len());

            // Spot-check: ternary weights should only contain {-scale, 0, scale}
            let unique_vals: std::collections::HashSet<i32> = w.q_proj.iter()
                .map(|&v| (v * 1000.0).round() as i32)
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .take(20)
                .collect();
            println!("  q_proj unique vals (sample, ×1000): {:?}", {
                let mut v: Vec<_> = unique_vals.into_iter().collect();
                v.sort();
                v
            });
        }
    }

    // Load embed_tokens
    println!("\n--- Embeddings ---");
    match loader.load_embed_tokens() {
        Err(e) => eprintln!("  load_embed_tokens failed: {}", e),
        Ok(e) => println!("  embed_tokens: {:?}", e.dim()),
    }

    // Load final norm
    match loader.load_final_norm() {
        Err(e) => eprintln!("  load_final_norm failed: {}", e),
        Ok(n) => println!("  final_norm:   len={}", n.len()),
    }
}
