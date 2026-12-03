#!/usr/bin/env python3
"""
Llama/TinyLlama Model Evaluation Script

Tests Llama-family models across math, English, history, coding, and fiction domains.
Supports TinyLlama-1.1B, Llama-2-7B, and other Llama variants.

Key architectural differences from GPT-2:
- RoPE (Rotary Position Embeddings)
- RMSNorm instead of LayerNorm
- SiLU activation in gated FFN
- Grouped Query Attention (some variants)

Usage:
    # Run with HuggingFace TinyLlama
    python test_llama.py --model tinyllama --mode huggingface

    # Run with ternary-quantized model
    python test_llama.py --model tinyllama --mode ternary --weights path/to/weights

    # Run specific domains
    python test_llama.py --model tinyllama --domains math coding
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
# Llama Model Configurations
# =============================================================================

LLAMA_CONFIGS = {
    "tinyllama": {
        "hf_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "d_model": 2048,
        "n_layers": 22,
        "n_heads": 32,
        "n_kv_heads": 4,  # GQA
        "intermediate_size": 5632,
        "vocab_size": 32000,
        "max_seq_len": 2048,
        "rope_theta": 10000.0,
        "norm_type": "rmsnorm",
        "activation": "silu",
    },
    "llama2-7b": {
        "hf_name": "meta-llama/Llama-2-7b-hf",
        "d_model": 4096,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 32,  # MHA (no GQA)
        "intermediate_size": 11008,
        "vocab_size": 32000,
        "max_seq_len": 4096,
        "rope_theta": 10000.0,
        "norm_type": "rmsnorm",
        "activation": "silu",
    },
    "llama2-13b": {
        "hf_name": "meta-llama/Llama-2-13b-hf",
        "d_model": 5120,
        "n_layers": 40,
        "n_heads": 40,
        "n_kv_heads": 40,
        "intermediate_size": 13824,
        "vocab_size": 32000,
        "max_seq_len": 4096,
        "rope_theta": 10000.0,
        "norm_type": "rmsnorm",
        "activation": "silu",
    },
    "llama3-8b": {
        "hf_name": "meta-llama/Meta-Llama-3-8B",
        "d_model": 4096,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 8,  # GQA
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "max_seq_len": 8192,
        "rope_theta": 500000.0,
        "norm_type": "rmsnorm",
        "activation": "silu",
    },
}


# =============================================================================
# HuggingFace Generator
# =============================================================================

class HuggingFaceLlamaGenerator:
    """Generator using HuggingFace transformers."""

    def __init__(self, model_name: str, config: dict):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError:
            print("ERROR: transformers and torch required for HuggingFace mode")
            print("Install with: pip install transformers torch")
            sys.exit(1)

        print(f"Loading HuggingFace model: {config['hf_name']}...")

        # Some models require authentication
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config["hf_name"])
            self.model = AutoModelForCausalLM.from_pretrained(
                config["hf_name"],
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
            )
        except Exception as e:
            print(f"Error loading model: {e}")
            print("For Llama models, you may need to authenticate with HuggingFace")
            print("Run: huggingface-cli login")
            sys.exit(1)

        self.model.eval()

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        import torch

        # Format as chat for chat models
        if "chat" in self.tokenizer.name_or_path.lower():
            formatted_prompt = f"<|user|>\n{prompt}<|assistant|>\n"
        else:
            formatted_prompt = prompt

        # Tokenize
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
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
        response = full_text[len(formatted_prompt):].strip()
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

class TernaryLlamaGenerator:
    """Generator using ternary-quantized Llama model via Rust PyO3 bindings."""

    def __init__(self, weights_path: str, config: dict):
        try:
            import sds_quantization as sds
            import numpy as np
            from transformers import AutoTokenizer
        except ImportError as e:
            print(f"ERROR: Missing required packages: {e}")
            print("Install with: maturin develop (in python/ dir) and uv pip install transformers numpy")
            sys.exit(1)

        print(f"Loading ternary Llama model from: {weights_path}")
        print(f"Config: d_model={config['d_model']}, n_layers={config['n_layers']}")
        print(f"        GQA: {config['n_heads']} heads / {config['n_kv_heads']} KV heads")
        print(f"        RoPE theta={config['rope_theta']}")

        self.weights_path = Path(weights_path)
        self.config = config

        # Load tokenizer from HuggingFace
        self.tokenizer = AutoTokenizer.from_pretrained(config["hf_name"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create model configuration
        model_config = sds.TernaryModelConfig.tiny_llama()

        # Load weights into container
        weights = sds.WeightContainer()

        # Load embeddings
        embed_tokens = np.load(self.weights_path / "embed_tokens.weight.npy")
        weights.add_weight("embed_tokens.weight", embed_tokens)

        # Load final RMSNorm
        norm_weight = np.load(self.weights_path / "norm.weight.npy")
        weights.add_weight_1d("norm.weight", norm_weight)

        # Load LM head (if not tied)
        lm_head_path = self.weights_path / "lm_head.weight.npy"
        if lm_head_path.exists():
            lm_head = np.load(lm_head_path)
            weights.add_weight("lm_head.weight", lm_head)

        # Load layer weights
        n_layers = config["n_layers"]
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

        # Build model
        self.model = sds.ModelLoader.build_model(weights, model_config, "llama")
        self.engine = sds.InferenceEngine(self.model)

        print(f"Ternary Llama loaded: vocab_size={self.engine.vocab_size}")

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        import sds_quantization as sds

        # Format as chat for chat models
        if "chat" in self.tokenizer.name_or_path.lower():
            formatted_prompt = f"<|user|>\n{prompt}<|assistant|>\n"
        else:
            formatted_prompt = prompt

        # Tokenize prompt
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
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
    parser = argparse.ArgumentParser(description="Evaluate Llama-family models")
    parser.add_argument(
        "--model",
        choices=list(LLAMA_CONFIGS.keys()),
        default="tinyllama",
        help="Llama variant to evaluate"
    )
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

    args = parser.parse_args()

    # Get config
    config = LLAMA_CONFIGS[args.model]

    # Create generator
    if args.mode == "huggingface":
        generator = HuggingFaceLlamaGenerator(args.model, config)
    else:
        if not args.weights:
            print("ERROR: --weights required for ternary mode")
            sys.exit(1)
        generator = TernaryLlamaGenerator(args.weights, config)

    # Create harness
    harness = EvalHarness(
        model_name=f"{args.model} ({args.mode})",
        generate_fn=generator.generate,
        model_config=config,
        max_tokens=args.max_tokens,
    )

    # Run evaluation
    report = harness.run_evaluation(domains=args.domains)

    # Save results
    output_path = args.output or f"results/llama_{args.model}_{args.mode}_eval.json"
    harness.save_report(report, output_path)

    print(f"\nEvaluation complete!")
    print(f"Overall accuracy: {report.overall_accuracy*100:.1f}%")

    # Print architecture info
    print(f"\nArchitecture notes:")
    print(f"  - RoPE: theta={config['rope_theta']}")
    print(f"  - GQA: {config['n_heads']} query heads / {config['n_kv_heads']} KV heads")
    print(f"  - Memory reduction: {100*(1 - config['n_kv_heads']/config['n_heads']):.0f}% vs MHA")

    return 0 if report.overall_accuracy > 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
