#!/usr/bin/env python3
"""
GPT-2 Model Evaluation Script

Tests GPT-2 (Small, Medium, Large) across math, English, history, coding, and fiction domains.
Supports both HuggingFace reference and ternary-quantized inference.

Usage:
    # Run with HuggingFace reference model
    python test_gpt2.py --model gpt2 --mode huggingface

    # Run with ternary-quantized model (requires weights)
    python test_gpt2.py --model gpt2 --mode ternary --weights path/to/weights

    # Run specific domains
    python test_gpt2.py --model gpt2-medium --domains math coding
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
# GPT-2 Model Configurations
# =============================================================================

GPT2_CONFIGS = {
    "gpt2": {
        "hf_name": "gpt2",
        "d_model": 768,
        "n_layers": 12,
        "n_heads": 12,
        "vocab_size": 50257,
        "max_seq_len": 1024,
    },
    "gpt2-medium": {
        "hf_name": "gpt2-medium",
        "d_model": 1024,
        "n_layers": 24,
        "n_heads": 16,
        "vocab_size": 50257,
        "max_seq_len": 1024,
    },
    "gpt2-large": {
        "hf_name": "gpt2-large",
        "d_model": 1280,
        "n_layers": 36,
        "n_heads": 20,
        "vocab_size": 50257,
        "max_seq_len": 1024,
    },
    "gpt2-xl": {
        "hf_name": "gpt2-xl",
        "d_model": 1600,
        "n_layers": 48,
        "n_heads": 25,
        "vocab_size": 50257,
        "max_seq_len": 1024,
    },
}


# =============================================================================
# HuggingFace Generator
# =============================================================================

class HuggingFaceGPT2Generator:
    """Generator using HuggingFace transformers."""

    def __init__(self, model_name: str = "gpt2"):
        try:
            from transformers import GPT2LMHeadModel, GPT2Tokenizer
            import torch
        except ImportError:
            print("ERROR: transformers and torch required for HuggingFace mode")
            print("Install with: pip install transformers torch")
            sys.exit(1)

        print(f"Loading HuggingFace model: {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.eval()

        # Set pad token
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")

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

class TernaryGPT2Generator:
    """Generator using ternary-quantized model via Rust PyO3 bindings."""

    def __init__(self, weights_path: str, config: dict, qtc_path: str = None):
        try:
            import sds_quantization as sds
            import numpy as np
            from transformers import GPT2Tokenizer
        except ImportError as e:
            print(f"ERROR: Missing required packages: {e}")
            print("Install with: maturin develop (in python/ dir) and uv pip install transformers numpy")
            sys.exit(1)

        print(f"Loading ternary GPT-2 from: {weights_path}")
        self.weights_path = Path(weights_path)
        self.config = config

        # Load tokenizer from HuggingFace
        self.tokenizer = GPT2Tokenizer.from_pretrained(config["hf_name"])
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create model configuration
        model_config = sds.TernaryModelConfig.gpt2_small()

        # Load weights into container
        weights = sds.WeightContainer()

        # Load embeddings
        wte = np.load(self.weights_path / "wte.weight.npy")
        wpe = np.load(self.weights_path / "wpe.weight.npy")
        weights.add_weight("wte.weight", wte)
        weights.add_weight("wpe.weight", wpe)

        # Load final layer norm
        ln_f_w = np.load(self.weights_path / "ln_f.weight.npy")
        ln_f_b = np.load(self.weights_path / "ln_f.bias.npy")
        weights.add_weight_1d("ln_f.weight", ln_f_w)
        weights.add_weight_1d("ln_f.bias", ln_f_b)

        # Load layer weights
        n_layers = config["n_layers"]
        for layer_idx in range(n_layers):
            layer_dir = self.weights_path / f"layer_{layer_idx}"

            # Attention layer norm
            weights.add_weight_1d(
                f"h.{layer_idx}.ln_1.weight",
                np.load(layer_dir / "attn_ln.weight.npy")
            )
            weights.add_weight_1d(
                f"h.{layer_idx}.ln_1.bias",
                np.load(layer_dir / "attn_ln.bias.npy")
            )

            # Attention projections
            weights.add_weight(
                f"h.{layer_idx}.attn.q_proj.weight",
                np.load(layer_dir / "q_proj.weight.npy")
            )
            weights.add_weight(
                f"h.{layer_idx}.attn.k_proj.weight",
                np.load(layer_dir / "k_proj.weight.npy")
            )
            weights.add_weight(
                f"h.{layer_idx}.attn.v_proj.weight",
                np.load(layer_dir / "v_proj.weight.npy")
            )
            weights.add_weight(
                f"h.{layer_idx}.attn.c_proj.weight",
                np.load(layer_dir / "o_proj.weight.npy")
            )

            # FFN layer norm
            weights.add_weight_1d(
                f"h.{layer_idx}.ln_2.weight",
                np.load(layer_dir / "ffn_ln.weight.npy")
            )
            weights.add_weight_1d(
                f"h.{layer_idx}.ln_2.bias",
                np.load(layer_dir / "ffn_ln.bias.npy")
            )

            # FFN projections
            weights.add_weight(
                f"h.{layer_idx}.mlp.c_fc.weight",
                np.load(layer_dir / "up_proj.weight.npy")
            )
            weights.add_weight(
                f"h.{layer_idx}.mlp.c_proj.weight",
                np.load(layer_dir / "down_proj.weight.npy")
            )

        print(f"Loaded {len(weights)} weights")

        # Check for QTC calibration file
        qtc_file = qtc_path or (self.weights_path / "calibration.qtc")
        if qtc_file and Path(qtc_file).exists():
            print(f"Loading QTC calibration from: {qtc_file}")
            self.model = sds.ModelLoader.build_model_with_calibration(
                weights, model_config, "gpt2", str(qtc_file)
            )
            print("Model built with per-channel calibration scales")
        else:
            print("No QTC calibration found, using vanilla ternary quantization")
            self.model = sds.ModelLoader.build_model(weights, model_config, "gpt2")

        self.engine = sds.InferenceEngine(self.model)
        print(f"Ternary GPT-2 loaded: vocab_size={self.engine.vocab_size}")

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
    parser = argparse.ArgumentParser(description="Evaluate GPT-2 models")
    parser.add_argument(
        "--model",
        choices=list(GPT2_CONFIGS.keys()),
        default="gpt2",
        help="GPT-2 variant to evaluate"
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
    parser.add_argument(
        "--qtc",
        type=str,
        default=None,
        help="Path to QTC calibration file (ternary mode only). Defaults to weights/calibration.qtc"
    )

    args = parser.parse_args()

    # Get config
    config = GPT2_CONFIGS[args.model]

    # Create generator
    if args.mode == "huggingface":
        generator = HuggingFaceGPT2Generator(config["hf_name"])
    else:
        if not args.weights:
            print("ERROR: --weights required for ternary mode")
            sys.exit(1)
        generator = TernaryGPT2Generator(args.weights, config, args.qtc)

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
    output_path = args.output or f"results/gpt2_{args.model}_{args.mode}_eval.json"
    harness.save_report(report, output_path)

    print(f"\nEvaluation complete!")
    print(f"Overall accuracy: {report.overall_accuracy*100:.1f}%")

    return 0 if report.overall_accuracy > 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
