#!/usr/bin/env python3
"""
Download GPT-2 model weights from HuggingFace and export to CSV for Rust testing
"""

import numpy as np
from transformers import GPT2LMHeadModel
import csv
import sys

def export_layer_weights(name, weight_matrix, output_file):
    """Export weight matrix to CSV"""
    print(f"Exporting {name}: shape {weight_matrix.shape}")

    # Save to NPY format (more efficient for large matrices)
    npy_file = output_file.replace('.csv', '.npy')
    np.save(npy_file, weight_matrix)
    print(f"  Saved to {npy_file}")

    # Also save metadata to CSV
    meta_file = output_file.replace('.csv', '_meta.csv')
    with open(meta_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer_name', 'shape', 'dtype', 'mean', 'std', 'min', 'max'])
        writer.writerow([
            name,
            f"{weight_matrix.shape}",
            str(weight_matrix.dtype),
            float(weight_matrix.mean()),
            float(weight_matrix.std()),
            float(weight_matrix.min()),
            float(weight_matrix.max())
        ])
    print(f"  Metadata saved to {meta_file}")

def main():
    print("=" * 70)
    print("Downloading GPT-2 Small from HuggingFace...")
    print("=" * 70)

    # Load GPT-2 small model (124M parameters)
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    print(f"\nModel loaded: {model.config.n_layer} layers, {model.config.n_head} heads")
    print(f"d_model = {model.config.n_embd}, vocab_size = {model.config.vocab_size}")

    # Export first layer weights for testing
    layer_0 = model.transformer.h[0]

    # Attention weights
    print("\n--- Layer 0 Attention Weights ---")

    # Q, K, V projections (combined in GPT-2)
    c_attn_weight = layer_0.attn.c_attn.weight.detach().numpy()  # (768, 2304)
    print(f"c_attn (Q/K/V combined): {c_attn_weight.shape}")
    export_layer_weights("gpt2_layer0_c_attn", c_attn_weight, "gpt2_layer0_c_attn.csv")

    # Output projection
    c_proj_weight = layer_0.attn.c_proj.weight.detach().numpy()  # (768, 768)
    print(f"c_proj (attention output): {c_proj_weight.shape}")
    export_layer_weights("gpt2_layer0_c_proj", c_proj_weight, "gpt2_layer0_c_proj.csv")

    # FFN weights
    print("\n--- Layer 0 FFN Weights ---")

    # Up-projection (768 -> 3072)
    c_fc_weight = layer_0.mlp.c_fc.weight.detach().numpy()
    print(f"c_fc (FFN up): {c_fc_weight.shape}")
    export_layer_weights("gpt2_layer0_c_fc", c_fc_weight, "gpt2_layer0_c_fc.csv")

    # Down-projection (3072 -> 768)
    c_proj_mlp_weight = layer_0.mlp.c_proj.weight.detach().numpy()
    print(f"c_proj_mlp (FFN down): {c_proj_mlp_weight.shape}")
    export_layer_weights("gpt2_layer0_c_proj_mlp", c_proj_mlp_weight, "gpt2_layer0_c_proj_mlp.csv")

    # Export a few more layers for diversity
    print("\n--- Additional Layers ---")
    for layer_idx in [5, 11]:  # Middle and last layer
        layer = model.transformer.h[layer_idx]

        c_attn = layer.attn.c_attn.weight.detach().numpy()
        export_layer_weights(f"gpt2_layer{layer_idx}_c_attn", c_attn,
                           f"gpt2_layer{layer_idx}_c_attn.csv")

        c_fc = layer.mlp.c_fc.weight.detach().numpy()
        export_layer_weights(f"gpt2_layer{layer_idx}_c_fc", c_fc,
                           f"gpt2_layer{layer_idx}_c_fc.csv")

    print("\n" + "=" * 70)
    print("✓ GPT-2 weights exported successfully!")
    print("=" * 70)

    # Create index file
    with open("gpt2_weights_index.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer_name', 'file_prefix', 'description'])
        writer.writerow(['gpt2_layer0_c_attn', 'gpt2_layer0_c_attn', 'Layer 0 Q/K/V projection (768x2304)'])
        writer.writerow(['gpt2_layer0_c_proj', 'gpt2_layer0_c_proj', 'Layer 0 Attention output (768x768)'])
        writer.writerow(['gpt2_layer0_c_fc', 'gpt2_layer0_c_fc', 'Layer 0 FFN up (768x3072)'])
        writer.writerow(['gpt2_layer0_c_proj_mlp', 'gpt2_layer0_c_proj_mlp', 'Layer 0 FFN down (3072x768)'])
        writer.writerow(['gpt2_layer5_c_attn', 'gpt2_layer5_c_attn', 'Layer 5 Q/K/V projection'])
        writer.writerow(['gpt2_layer5_c_fc', 'gpt2_layer5_c_fc', 'Layer 5 FFN up'])
        writer.writerow(['gpt2_layer11_c_attn', 'gpt2_layer11_c_attn', 'Layer 11 (final) Q/K/V projection'])
        writer.writerow(['gpt2_layer11_c_fc', 'gpt2_layer11_c_fc', 'Layer 11 (final) FFN up'])

    print("\nWeight files created:")
    print("  - *.npy files contain the actual weight matrices")
    print("  - *_meta.csv files contain statistics")
    print("  - gpt2_weights_index.csv contains the index")

if __name__ == "__main__":
    main()
