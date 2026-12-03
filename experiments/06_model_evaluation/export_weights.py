#!/usr/bin/env python3
"""
Export HuggingFace model weights to .npy files for ternary inference.

This script exports transformer model weights to numpy format that can be
loaded by the Rust ternary inference engine via PyO3 bindings.

Usage:
    # Export GPT-2 Small
    python export_weights.py --model gpt2 --output weights/gpt2

    # Export TinyLlama
    python export_weights.py --model tinyllama --output weights/tinyllama

    # Export SmolLM3
    python export_weights.py --model smollm3 --output weights/smollm3
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Model configurations
MODEL_CONFIGS = {
    "gpt2": {
        "hf_name": "gpt2",
        "type": "gpt2",
    },
    "gpt2-medium": {
        "hf_name": "gpt2-medium",
        "type": "gpt2",
    },
    "gpt2-large": {
        "hf_name": "gpt2-large",
        "type": "gpt2",
    },
    "tinyllama": {
        "hf_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "type": "llama",
    },
    "smollm3": {
        "hf_name": "HuggingFaceTB/SmolLM3-3B",
        "type": "llama",
    },
}


def export_gpt2_weights(model_name: str, output_dir: Path):
    """Export GPT-2 model weights to .npy files."""
    try:
        from transformers import GPT2LMHeadModel
        import torch
    except ImportError:
        print("ERROR: transformers and torch required")
        print("Install with: uv pip install transformers torch")
        sys.exit(1)

    print(f"Loading GPT-2 model: {model_name}...")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    state_dict = model.state_dict()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Export token embeddings
    wte = state_dict["transformer.wte.weight"].numpy().astype(np.float32)
    np.save(output_dir / "wte.weight.npy", wte)
    print(f"  wte.weight: {wte.shape}")

    # Export position embeddings
    wpe = state_dict["transformer.wpe.weight"].numpy().astype(np.float32)
    np.save(output_dir / "wpe.weight.npy", wpe)
    print(f"  wpe.weight: {wpe.shape}")

    # Export final layer norm
    ln_f_weight = state_dict["transformer.ln_f.weight"].numpy().astype(np.float32)
    ln_f_bias = state_dict["transformer.ln_f.bias"].numpy().astype(np.float32)
    np.save(output_dir / "ln_f.weight.npy", ln_f_weight)
    np.save(output_dir / "ln_f.bias.npy", ln_f_bias)
    print(f"  ln_f: weight={ln_f_weight.shape}, bias={ln_f_bias.shape}")

    # Export layer weights
    n_layers = model.config.n_layer
    d_model = model.config.n_embd

    for layer_idx in range(n_layers):
        prefix = f"transformer.h.{layer_idx}"
        layer_dir = output_dir / f"layer_{layer_idx}"
        layer_dir.mkdir(exist_ok=True)

        # Attention layer norm
        attn_ln_w = state_dict[f"{prefix}.ln_1.weight"].numpy().astype(np.float32)
        attn_ln_b = state_dict[f"{prefix}.ln_1.bias"].numpy().astype(np.float32)
        np.save(layer_dir / "attn_ln.weight.npy", attn_ln_w)
        np.save(layer_dir / "attn_ln.bias.npy", attn_ln_b)

        # Attention QKV (combined in GPT-2)
        c_attn = state_dict[f"{prefix}.attn.c_attn.weight"].numpy().astype(np.float32)
        c_attn_bias = state_dict[f"{prefix}.attn.c_attn.bias"].numpy().astype(np.float32)

        # Split into Q, K, V (each d_model size)
        # GPT-2 stores as [d_model, 3*d_model]
        q_weight = c_attn[:, :d_model].copy()
        k_weight = c_attn[:, d_model:2*d_model].copy()
        v_weight = c_attn[:, 2*d_model:].copy()

        q_bias = c_attn_bias[:d_model].copy()
        k_bias = c_attn_bias[d_model:2*d_model].copy()
        v_bias = c_attn_bias[2*d_model:].copy()

        np.save(layer_dir / "q_proj.weight.npy", q_weight)
        np.save(layer_dir / "k_proj.weight.npy", k_weight)
        np.save(layer_dir / "v_proj.weight.npy", v_weight)
        np.save(layer_dir / "q_proj.bias.npy", q_bias)
        np.save(layer_dir / "k_proj.bias.npy", k_bias)
        np.save(layer_dir / "v_proj.bias.npy", v_bias)

        # Attention output projection
        c_proj = state_dict[f"{prefix}.attn.c_proj.weight"].numpy().astype(np.float32)
        c_proj_bias = state_dict[f"{prefix}.attn.c_proj.bias"].numpy().astype(np.float32)
        np.save(layer_dir / "o_proj.weight.npy", c_proj)
        np.save(layer_dir / "o_proj.bias.npy", c_proj_bias)

        # FFN layer norm
        ffn_ln_w = state_dict[f"{prefix}.ln_2.weight"].numpy().astype(np.float32)
        ffn_ln_b = state_dict[f"{prefix}.ln_2.bias"].numpy().astype(np.float32)
        np.save(layer_dir / "ffn_ln.weight.npy", ffn_ln_w)
        np.save(layer_dir / "ffn_ln.bias.npy", ffn_ln_b)

        # FFN up projection
        c_fc = state_dict[f"{prefix}.mlp.c_fc.weight"].numpy().astype(np.float32)
        c_fc_bias = state_dict[f"{prefix}.mlp.c_fc.bias"].numpy().astype(np.float32)
        np.save(layer_dir / "up_proj.weight.npy", c_fc)
        np.save(layer_dir / "up_proj.bias.npy", c_fc_bias)

        # FFN down projection
        c_proj_mlp = state_dict[f"{prefix}.mlp.c_proj.weight"].numpy().astype(np.float32)
        c_proj_mlp_bias = state_dict[f"{prefix}.mlp.c_proj.bias"].numpy().astype(np.float32)
        np.save(layer_dir / "down_proj.weight.npy", c_proj_mlp)
        np.save(layer_dir / "down_proj.bias.npy", c_proj_mlp_bias)

        if layer_idx == 0 or layer_idx == n_layers - 1:
            print(f"  Layer {layer_idx}: Q={q_weight.shape}, up={c_fc.shape}")

    print(f"\nExported {n_layers} layers to {output_dir}")

    # Write metadata
    metadata = {
        "model_name": model_name,
        "vocab_size": model.config.vocab_size,
        "d_model": model.config.n_embd,
        "n_layers": model.config.n_layer,
        "n_heads": model.config.n_head,
        "max_seq_len": model.config.n_positions,
        "type": "gpt2",
    }

    import json
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to {output_dir / 'metadata.json'}")
    return metadata


def export_llama_weights(model_name: str, output_dir: Path):
    """Export Llama-style model weights to .npy files."""
    try:
        from transformers import AutoModelForCausalLM
        import torch
    except ImportError:
        print("ERROR: transformers and torch required")
        print("Install with: uv pip install transformers torch")
        sys.exit(1)

    print(f"Loading Llama model: {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    state_dict = model.state_dict()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Export token embeddings
    embed_key = "model.embed_tokens.weight"
    embed = state_dict[embed_key].numpy().astype(np.float32)
    np.save(output_dir / "embed_tokens.weight.npy", embed)
    print(f"  embed_tokens.weight: {embed.shape}")

    # Export final layer norm
    norm_key = "model.norm.weight"
    norm_weight = state_dict[norm_key].numpy().astype(np.float32)
    np.save(output_dir / "norm.weight.npy", norm_weight)
    print(f"  norm.weight: {norm_weight.shape}")

    # Export LM head (if not tied)
    if "lm_head.weight" in state_dict:
        lm_head = state_dict["lm_head.weight"].numpy().astype(np.float32)
        np.save(output_dir / "lm_head.weight.npy", lm_head)
        print(f"  lm_head.weight: {lm_head.shape}")

    # Export layer weights
    n_layers = model.config.num_hidden_layers

    for layer_idx in range(n_layers):
        prefix = f"model.layers.{layer_idx}"
        layer_dir = output_dir / f"layer_{layer_idx}"
        layer_dir.mkdir(exist_ok=True)

        # Input layer norm (pre-attention)
        input_ln = state_dict[f"{prefix}.input_layernorm.weight"].numpy().astype(np.float32)
        np.save(layer_dir / "input_layernorm.weight.npy", input_ln)

        # Attention projections
        q_proj = state_dict[f"{prefix}.self_attn.q_proj.weight"].numpy().astype(np.float32)
        k_proj = state_dict[f"{prefix}.self_attn.k_proj.weight"].numpy().astype(np.float32)
        v_proj = state_dict[f"{prefix}.self_attn.v_proj.weight"].numpy().astype(np.float32)
        o_proj = state_dict[f"{prefix}.self_attn.o_proj.weight"].numpy().astype(np.float32)

        np.save(layer_dir / "q_proj.weight.npy", q_proj)
        np.save(layer_dir / "k_proj.weight.npy", k_proj)
        np.save(layer_dir / "v_proj.weight.npy", v_proj)
        np.save(layer_dir / "o_proj.weight.npy", o_proj)

        # Post-attention layer norm
        post_ln = state_dict[f"{prefix}.post_attention_layernorm.weight"].numpy().astype(np.float32)
        np.save(layer_dir / "post_attention_layernorm.weight.npy", post_ln)

        # FFN (gated)
        gate_proj = state_dict[f"{prefix}.mlp.gate_proj.weight"].numpy().astype(np.float32)
        up_proj = state_dict[f"{prefix}.mlp.up_proj.weight"].numpy().astype(np.float32)
        down_proj = state_dict[f"{prefix}.mlp.down_proj.weight"].numpy().astype(np.float32)

        np.save(layer_dir / "gate_proj.weight.npy", gate_proj)
        np.save(layer_dir / "up_proj.weight.npy", up_proj)
        np.save(layer_dir / "down_proj.weight.npy", down_proj)

        if layer_idx == 0 or layer_idx == n_layers - 1:
            print(f"  Layer {layer_idx}: Q={q_proj.shape}, gate={gate_proj.shape}")

    print(f"\nExported {n_layers} layers to {output_dir}")

    # Write metadata
    metadata = {
        "model_name": model_name,
        "vocab_size": model.config.vocab_size,
        "d_model": model.config.hidden_size,
        "n_layers": model.config.num_hidden_layers,
        "n_heads": model.config.num_attention_heads,
        "n_kv_heads": getattr(model.config, "num_key_value_heads", model.config.num_attention_heads),
        "intermediate_size": model.config.intermediate_size,
        "max_seq_len": getattr(model.config, "max_position_embeddings", 2048),
        "type": "llama",
    }

    import json
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to {output_dir / 'metadata.json'}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Export HuggingFace weights for ternary inference")
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()),
        required=True,
        help="Model to export"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for weights"
    )

    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model]
    output_dir = Path(args.output)

    print(f"Exporting {args.model} weights...")
    print(f"HuggingFace model: {config['hf_name']}")
    print(f"Output directory: {output_dir}")
    print()

    if config["type"] == "gpt2":
        export_gpt2_weights(config["hf_name"], output_dir)
    else:
        export_llama_weights(config["hf_name"], output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
