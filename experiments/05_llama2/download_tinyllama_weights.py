#!/usr/bin/env python3
"""
Download TinyLlama weights for vector alpha testing.

TinyLlama is a 1.1B parameter Llama 2 architecture model,
perfect for validating vector alpha across different architectures.

Architecture differences from GPT-2:
- Grouped-Query Attention (GQA) instead of multi-head attention
- RMSNorm instead of LayerNorm
- SwiGLU activation instead of GELU
- Rotary Position Embeddings (RoPE) instead of learned embeddings
"""

import torch
import numpy as np
from transformers import AutoModelForCausalLM
import csv

def main():
    print("Downloading TinyLlama-1.1B-Chat...")
    model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    print(f"Model architecture: {model.config.architectures}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Intermediate size: {model.config.intermediate_size}")
    print(f"Num layers: {model.config.num_hidden_layers}")
    print(f"Num attention heads: {model.config.num_attention_heads}")
    print(f"Num key-value heads: {model.config.num_key_value_heads}")

    # Export layers: 0 (early), 11 (mid), 21 (late)
    layers_to_export = [0, 11, 21]

    weights_index = []

    for layer_idx in layers_to_export:
        print(f"\nExporting layer {layer_idx}...")
        layer = model.model.layers[layer_idx]

        # Attention projections
        # Q projection
        q_proj_weight = layer.self_attn.q_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_q_proj.npy"
        np.save(filename, q_proj_weight)
        print(f"  Q projection: {q_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'q_proj',
            'shape': str(q_proj_weight.shape),
            'file': filename
        })

        # K projection
        k_proj_weight = layer.self_attn.k_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_k_proj.npy"
        np.save(filename, k_proj_weight)
        print(f"  K projection: {k_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'k_proj',
            'shape': str(k_proj_weight.shape),
            'file': filename
        })

        # V projection
        v_proj_weight = layer.self_attn.v_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_v_proj.npy"
        np.save(filename, v_proj_weight)
        print(f"  V projection: {v_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'v_proj',
            'shape': str(v_proj_weight.shape),
            'file': filename
        })

        # Output projection
        o_proj_weight = layer.self_attn.o_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_o_proj.npy"
        np.save(filename, o_proj_weight)
        print(f"  O projection: {o_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'o_proj',
            'shape': str(o_proj_weight.shape),
            'file': filename
        })

        # FFN projections
        # Gate projection (part of SwiGLU)
        gate_proj_weight = layer.mlp.gate_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_gate_proj.npy"
        np.save(filename, gate_proj_weight)
        print(f"  Gate projection: {gate_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'gate_proj',
            'shape': str(gate_proj_weight.shape),
            'file': filename
        })

        # Up projection (part of SwiGLU)
        up_proj_weight = layer.mlp.up_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_up_proj.npy"
        np.save(filename, up_proj_weight)
        print(f"  Up projection: {up_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'up_proj',
            'shape': str(up_proj_weight.shape),
            'file': filename
        })

        # Down projection
        down_proj_weight = layer.mlp.down_proj.weight.detach().numpy()
        filename = f"tinyllama_layer{layer_idx}_down_proj.npy"
        np.save(filename, down_proj_weight)
        print(f"  Down projection: {down_proj_weight.shape} -> {filename}")
        weights_index.append({
            'layer': layer_idx,
            'component': 'down_proj',
            'shape': str(down_proj_weight.shape),
            'file': filename
        })

    # Save index
    with open('tinyllama_weights_index.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['layer', 'component', 'shape', 'file'])
        writer.writeheader()
        writer.writerows(weights_index)

    print(f"\n✓ Exported {len(weights_index)} weight matrices")
    print("✓ Saved index to tinyllama_weights_index.csv")

    # Calculate total size
    total_params = sum(
        np.prod(np.load(entry['file']).shape)
        for entry in weights_index
    )
    total_mb = total_params * 4 / (1024 * 1024)  # float32 = 4 bytes
    print(f"✓ Total size: {total_mb:.1f} MB ({total_params:,} parameters)")

if __name__ == "__main__":
    main()
