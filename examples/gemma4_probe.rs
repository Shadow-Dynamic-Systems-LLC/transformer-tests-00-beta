//! Quick smoke-test: open Gemma 4 model directory, inspect header, load one layer.
//!
//! Run with:
//!   cargo run --release --example gemma4_probe -- MODEL_DIR

use sds_quantization::gemma4::Gemma4Loader;
use std::path::Path;

fn main() {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "experiments/gemma-4-E2B-it".to_string());
    let dir = Path::new(&model_dir);

    println!("Opening Gemma 4 model at: {}", dir.display());

    let loader = match Gemma4Loader::open(dir) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR opening model: {}", e);
            std::process::exit(1);
        }
    };

    let cfg = &loader.config.text_config;
    println!(
        "Config: {} layers, {} experts (top-{}), hidden={}, head_dim={}/{}",
        cfg.num_hidden_layers,
        cfg.num_experts,
        cfg.top_k_experts,
        cfg.hidden_size,
        cfg.head_dim,
        cfg.global_head_dim
    );
    println!("Total tensors in file: {}", loader.n_tensors());
    println!(
        "Text-model tensors:    {}",
        loader.text_tensor_names().len()
    );

    // Probe selected layers. Defaults to layer 0 and 5 when none are provided.
    let layers: Vec<usize> = std::env::args()
        .skip(2)
        .filter_map(|arg| arg.parse::<usize>().ok())
        .take(2)
        .collect();
    let layers = if layers.is_empty() {
        vec![0usize, 5usize]
    } else {
        layers
    };

    for layer_idx in layers {
        println!(
            "\n--- Layer {} ({:?}) ---",
            layer_idx, cfg.layer_types[layer_idx]
        );
        match loader.load_layer(layer_idx) {
            Err(e) => eprintln!("  load_layer({}) failed: {}", layer_idx, e),
            Ok(w) => {
                println!("  q_proj:            {:?}", w.q_proj.dim());
                println!("  k_proj:            {:?}", w.k_proj.dim());
                match &w.v_proj {
                    Some(v) => println!("  v_proj:            {:?}", v.dim()),
                    None => println!("  v_proj:            (tied k=v, no v_proj)"),
                }
                println!("  o_proj:            {:?}", w.o_proj.dim());
                println!("  q_norm:            len={}", w.q_norm.len());
                println!("  layer_scalar:      {}", w.layer_scalar);
                println!("  mlp_gate:          {:?}", w.mlp_gate.dim());
                println!(
                    "  router_proj:       {:?}",
                    w.router_proj.as_ref().map(|tensor| tensor.dim())
                );
                println!(
                    "  per_expert_scale:  {:?}",
                    w.per_expert_scale.as_ref().map(|tensor| tensor.len())
                );
                println!(
                    "  experts_gate_up:   {:?}",
                    w.experts_gate_up.as_ref().map(|tensor| tensor.dim())
                );
                println!(
                    "  experts_down:      {:?}",
                    w.experts_down.as_ref().map(|tensor| tensor.dim())
                );
                println!(
                    "  pre_ffn_norm_2:    {:?}",
                    w.pre_ffn_norm_2.as_ref().map(|tensor| tensor.len())
                );
                println!(
                    "  post_ffn_norm_1:   {:?}",
                    w.post_ffn_norm_1.as_ref().map(|tensor| tensor.len())
                );
                println!(
                    "  post_ffn_norm_2:   {:?}",
                    w.post_ffn_norm_2.as_ref().map(|tensor| tensor.len())
                );
                println!(
                    "  per_layer_input_gate: {:?}",
                    w.per_layer_input_gate.as_ref().map(|tensor| tensor.dim())
                );
                println!(
                    "  per_layer_projection: {:?}",
                    w.per_layer_projection.as_ref().map(|tensor| tensor.dim())
                );
                println!(
                    "  post_per_layer_input_norm: {:?}",
                    w.post_per_layer_input_norm
                        .as_ref()
                        .map(|tensor| tensor.len())
                );

                // Verify expert split works
                if let (Some(gate), Some(down)) = (
                    w.split_experts_gate_up(
                        cfg.num_experts,
                        cfg.moe_intermediate_size,
                        cfg.hidden_size,
                    ),
                    w.split_experts_down(
                        cfg.num_experts,
                        cfg.moe_intermediate_size,
                        cfg.hidden_size,
                    ),
                ) {
                    println!("  split gate[0]:     {:?}", gate[0].0.dim());
                    println!("  split down[0]:     {:?}", down[0].dim());
                } else {
                    println!("  split gate/down:    (not available)");
                }
            }
        }
    }
}
