#!/usr/bin/env python3
"""
SmolLM3-3B Model Evaluation Script

Tests SmolLM3-3B across math, English, history, coding, and fiction domains.
This model has unique architectural features:

Key SmolLM3 features:
- GQA: 16 query heads, 4 KV heads (75% memory reduction)
- RoPE: theta=5,000,000 (very high for long context)
- Selective RoPE: [1,1,1,0] pattern - every 4th layer skips RoPE
- 36 layers, 2048 hidden dim, 128 head dim
- 65536 max context length

Usage:
    # Run with HuggingFace reference model
    python test_smollm3.py --mode huggingface

    # Run with ternary-quantized model
    python test_smollm3.py --mode ternary --weights path/to/weights

    # Run specific domains
    python test_smollm3.py --domains math coding fiction
"""

import argparse
import sys
import time
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from prompts import get_all_prompts, get_prompts_by_domain
from eval_harness import EvalHarness, GenerationResult


# =============================================================================
# SmolLM3 Model Configuration
# =============================================================================

SMOLLM3_CONFIG = {
    "hf_name": "HuggingFaceTB/SmolLM3-3B",
    "d_model": 2048,
    "n_layers": 36,
    "n_heads": 16,
    "n_kv_heads": 4,  # GQA: 4x reduction
    "d_head": 128,  # 2048 / 16 = 128
    "intermediate_size": 11008,
    "vocab_size": 128256,
    "max_seq_len": 65536,
    "rope_theta": 5_000_000.0,  # Very high for long context
    "rope_pattern": [True, True, True, False],  # Every 4th layer skips RoPE
    "norm_type": "rmsnorm",
    "norm_eps": 1e-6,
    "activation": "silu",
    "ffn_type": "gated",
    "tie_embeddings": True,
}


def layer_uses_rope(layer_idx: int) -> bool:
    """Check if a layer uses RoPE based on SmolLM3's [1,1,1,0] pattern."""
    return (layer_idx % 4) != 3


def get_rope_layers():
    """Get list of layers that use RoPE."""
    return [i for i in range(36) if layer_uses_rope(i)]


def get_no_rope_layers():
    """Get list of layers that skip RoPE."""
    return [i for i in range(36) if not layer_uses_rope(i)]


# =============================================================================
# HuggingFace Generator
# =============================================================================

class HuggingFaceSmolLM3Generator:
    """Generator using HuggingFace transformers."""

    def __init__(self):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError:
            print("ERROR: transformers and torch required for HuggingFace mode")
            print("Install with: pip install transformers torch")
            sys.exit(1)

        print(f"Loading HuggingFace model: {SMOLLM3_CONFIG['hf_name']}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(SMOLLM3_CONFIG["hf_name"])
            self.model = AutoModelForCausalLM.from_pretrained(
                SMOLLM3_CONFIG["hf_name"],
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
            )
        except Exception as e:
            print(f"Error loading SmolLM3: {e}")
            print("This model may require specific transformers version or authentication")
            sys.exit(1)

        self.model.eval()

        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        print(f"Model loaded on {self.device}")
        print(f"Architecture: {SMOLLM3_CONFIG['n_layers']} layers, "
              f"{SMOLLM3_CONFIG['n_heads']} heads ({SMOLLM3_CONFIG['n_kv_heads']} KV)")
        print(f"RoPE: theta={SMOLLM3_CONFIG['rope_theta']:.0f}, "
              f"selective pattern (27 RoPE, 9 no-RoPE)")

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        import torch

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        # Generate
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.time() - start_time

        # Decode
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = full_text[len(prompt):].strip()
        tokens_generated = outputs.shape[1] - input_len

        return GenerationResult(
            prompt=prompt,
            response=response,
            tokens_generated=tokens_generated,
            time_seconds=elapsed,
            tokens_per_second=tokens_generated / elapsed if elapsed > 0 else 0,
        )


# =============================================================================
# Ternary Generator (using PyO3 bindings)
# =============================================================================

class TernarySmolLM3Generator:
    """Generator using ternary-quantized SmolLM3 model via Rust PyO3 bindings."""

    def __init__(self, weights_path: str):
        try:
            import sds_quantization as sds
            import numpy as np
            from transformers import AutoTokenizer
        except ImportError as e:
            print(f"ERROR: Missing required packages: {e}")
            print("Install with: maturin develop (in python/ dir) and uv pip install transformers numpy")
            sys.exit(1)

        print(f"Loading ternary SmolLM3 model from: {weights_path}")
        print(f"\nSmolLM3 Architecture:")
        print(f"  - Layers: {SMOLLM3_CONFIG['n_layers']}")
        print(f"  - Hidden: {SMOLLM3_CONFIG['d_model']}")
        print(f"  - Heads: {SMOLLM3_CONFIG['n_heads']} query / {SMOLLM3_CONFIG['n_kv_heads']} KV")
        print(f"  - RoPE theta: {SMOLLM3_CONFIG['rope_theta']:.0f}")
        print(f"  - RoPE pattern: [1,1,1,0] x 9")
        print(f"  - RoPE layers: {len(get_rope_layers())} (layers {get_no_rope_layers()} skip)")

        self.weights_path = Path(weights_path)

        # Load tokenizer from HuggingFace
        self.tokenizer = AutoTokenizer.from_pretrained(SMOLLM3_CONFIG["hf_name"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create model configuration
        model_config = sds.TernaryModelConfig.smollm3_3b()

        # Load weights into container
        weights = sds.WeightContainer()

        # Load embeddings
        embed_tokens = np.load(self.weights_path / "embed_tokens.weight.npy")
        weights.add_weight("embed_tokens.weight", embed_tokens)

        # Load final RMSNorm
        norm_weight = np.load(self.weights_path / "norm.weight.npy")
        weights.add_weight_1d("norm.weight", norm_weight)

        # Load LM head (if not tied - SmolLM3 ties embeddings)
        lm_head_path = self.weights_path / "lm_head.weight.npy"
        if lm_head_path.exists():
            lm_head = np.load(lm_head_path)
            weights.add_weight("lm_head.weight", lm_head)

        # Load layer weights
        n_layers = SMOLLM3_CONFIG["n_layers"]
        for layer_idx in range(n_layers):
            layer_dir = self.weights_path / f"layer_{layer_idx}"

            # Input layer norm (pre-attention)
            weights.add_weight_1d(
                f"model.layers.{layer_idx}.input_layernorm.weight",
                np.load(layer_dir / "input_layernorm.weight.npy")
            )

            # Attention projections
            weights.add_weight(
                f"model.layers.{layer_idx}.self_attn.q_proj.weight",
                np.load(layer_dir / "q_proj.weight.npy")
            )
            weights.add_weight(
                f"model.layers.{layer_idx}.self_attn.k_proj.weight",
                np.load(layer_dir / "k_proj.weight.npy")
            )
            weights.add_weight(
                f"model.layers.{layer_idx}.self_attn.v_proj.weight",
                np.load(layer_dir / "v_proj.weight.npy")
            )
            weights.add_weight(
                f"model.layers.{layer_idx}.self_attn.o_proj.weight",
                np.load(layer_dir / "o_proj.weight.npy")
            )

            # Post-attention layer norm
            weights.add_weight_1d(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight",
                np.load(layer_dir / "post_attention_layernorm.weight.npy")
            )

            # Gated FFN projections
            weights.add_weight(
                f"model.layers.{layer_idx}.mlp.gate_proj.weight",
                np.load(layer_dir / "gate_proj.weight.npy")
            )
            weights.add_weight(
                f"model.layers.{layer_idx}.mlp.up_proj.weight",
                np.load(layer_dir / "up_proj.weight.npy")
            )
            weights.add_weight(
                f"model.layers.{layer_idx}.mlp.down_proj.weight",
                np.load(layer_dir / "down_proj.weight.npy")
            )

        print(f"Loaded {len(weights)} weights")

        # Build model using SmolLM3 naming convention
        self.model = sds.ModelLoader.build_model(weights, model_config, "smollm3")
        self.engine = sds.InferenceEngine(self.model)

        print(f"Ternary SmolLM3 loaded: vocab_size={self.engine.vocab_size}")

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        import sds_quantization as sds

        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_tokens = inputs["input_ids"][0].tolist()

        # Create generation config
        gen_config = sds.GenerationConfig(
            max_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            seed=42,
        )
        gen_config.with_eos_token(self.tokenizer.eos_token_id)
        gen_config.with_include_prompt(False)

        # Generate
        start_time = time.time()
        result = self.engine.generate(prompt_tokens, gen_config)
        elapsed = time.time() - start_time

        # Decode response
        response = self.tokenizer.decode(result.tokens, skip_special_tokens=True)

        return GenerationResult(
            prompt=prompt,
            response=response,
            tokens_generated=result.generated_count,
            time_seconds=elapsed,
            tokens_per_second=result.tokens_per_second,
        )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate SmolLM3-3B model")
    parser.add_argument(
        "--mode",
        choices=["huggingface", "ternary"],
        default="huggingface",
        help="Inference mode"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to ternary weights (required for ternary mode)"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=["math", "english", "history", "coding", "fiction"],
        default=None,
        help="Specific domains to evaluate (default: all)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens per generation"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results"
    )
    parser.add_argument(
        "--show-architecture",
        action="store_true",
        help="Show detailed architecture info and exit"
    )

    args = parser.parse_args()

    # Show architecture details
    if args.show_architecture:
        print("=" * 60)
        print("SmolLM3-3B Architecture Details")
        print("=" * 60)
        print(f"\nGeneral:")
        print(f"  Model: {SMOLLM3_CONFIG['hf_name']}")
        print(f"  Vocab size: {SMOLLM3_CONFIG['vocab_size']:,}")
        print(f"  Max context: {SMOLLM3_CONFIG['max_seq_len']:,}")

        print(f"\nAttention:")
        print(f"  Hidden dim: {SMOLLM3_CONFIG['d_model']}")
        print(f"  Layers: {SMOLLM3_CONFIG['n_layers']}")
        print(f"  Query heads: {SMOLLM3_CONFIG['n_heads']}")
        print(f"  KV heads: {SMOLLM3_CONFIG['n_kv_heads']} (GQA)")
        print(f"  Head dim: {SMOLLM3_CONFIG['d_head']}")
        print(f"  KV memory reduction: {100*(1 - SMOLLM3_CONFIG['n_kv_heads']/SMOLLM3_CONFIG['n_heads']):.0f}%")

        print(f"\nRoPE (Rotary Position Embeddings):")
        print(f"  Theta: {SMOLLM3_CONFIG['rope_theta']:,.0f}")
        print(f"  Pattern: [RoPE, RoPE, RoPE, NoRoPE] x 9")
        print(f"  Layers with RoPE: {get_rope_layers()[:6]}...  ({len(get_rope_layers())} total)")
        print(f"  Layers without RoPE: {get_no_rope_layers()}  ({len(get_no_rope_layers())} total)")

        print(f"\nFFN:")
        print(f"  Type: {SMOLLM3_CONFIG['ffn_type']}")
        print(f"  Intermediate size: {SMOLLM3_CONFIG['intermediate_size']:,}")
        print(f"  Activation: {SMOLLM3_CONFIG['activation']}")

        print(f"\nNormalization:")
        print(f"  Type: {SMOLLM3_CONFIG['norm_type']}")
        print(f"  Epsilon: {SMOLLM3_CONFIG['norm_eps']}")

        print(f"\nOther:")
        print(f"  Tie embeddings: {SMOLLM3_CONFIG['tie_embeddings']}")
        return 0

    # Create generator
    if args.mode == "huggingface":
        generator = HuggingFaceSmolLM3Generator()
    else:
        if not args.weights:
            print("ERROR: --weights required for ternary mode")
            sys.exit(1)
        generator = TernarySmolLM3Generator(args.weights)

    # Create harness
    harness = EvalHarness(
        model_name=f"SmolLM3-3B ({args.mode})",
        generate_fn=generator.generate,
        model_config=SMOLLM3_CONFIG,
        max_tokens=args.max_tokens,
    )

    # Run evaluation
    report = harness.run_evaluation(domains=args.domains)

    # Save results
    output_path = args.output or f"results/smollm3_{args.mode}_eval.json"
    harness.save_report(report, output_path)

    print(f"\nEvaluation complete!")
    print(f"Overall accuracy: {report.overall_accuracy*100:.1f}%")

    # Print SmolLM3-specific metrics
    print(f"\nSmolLM3-specific notes:")
    print(f"  - GQA: 4 KV heads serving 16 query heads (75% KV cache reduction)")
    print(f"  - RoPE: High theta ({SMOLLM3_CONFIG['rope_theta']:,.0f}) for 65K context")
    print(f"  - Selective RoPE: 9/36 layers skip RoPE (layers 3,7,11,15,19,23,27,31,35)")

    return 0 if report.overall_accuracy > 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
