#!/usr/bin/env python3
"""
Scaling Law Comparison: SQ-Split vs SQ-Unified

A reusable tool for comparing quantization scaling laws on transformer models.

Usage:
    python scaling_comparison.py --model gpt2
    python scaling_comparison.py --model tinyllama --alpha-steps 21
    python scaling_comparison.py --model HuggingFaceTB/SmolLM3-3B --type llama

Requirements:
    pip install torch transformers numpy accelerate
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM, GPT2LMHeadModel
except ImportError:
    print("Required: pip install torch transformers accelerate")
    sys.exit(1)


# =============================================================================
# Scaling Laws
# =============================================================================

def sq_split(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """SQ-Split: s = A^α / B^(1-α)"""
    b_safe = np.maximum(b, 1e-8)
    return np.power(a, alpha) / np.power(b_safe, 1.0 - alpha)


def sq_unified(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """SQ-Unified: s = (A/B)^α"""
    b_safe = np.maximum(b, 1e-8)
    return np.power(a / b_safe, alpha)


# =============================================================================
# Quantization
# =============================================================================

def quantize_symmetric(x: np.ndarray, bits: int = 8) -> Tuple[np.ndarray, float]:
    """Uniform symmetric k-bit quantization."""
    q_max = 2 ** (bits - 1) - 1
    scale = np.abs(x).max() / q_max
    if scale < 1e-10:
        return x, scale
    x_q = np.round(x / scale).clip(-q_max, q_max)
    return x_q * scale, scale


def compute_mse(
    activations: np.ndarray,
    weights: np.ndarray,
    scales: np.ndarray,
    bits: int = 8,
) -> float:
    """Compute MSE after quantizing activations and per-channel-scaled weights.

    Activations are quantized on their own grid; the scaled weights W * s
    share one quantization grid across output channels; the product is
    divided back by s per channel so it estimates the unscaled X @ W.
    (A previous version compared the scaled product directly against the
    unscaled ground truth, biasing every sweep toward s ≈ 1, i.e. α=0.)
    """
    ground_truth = activations @ weights
    scales_safe = np.maximum(scales, 1e-10)
    w_scaled = weights * scales_safe
    x_q, _ = quantize_symmetric(activations, bits)
    w_q, _ = quantize_symmetric(w_scaled, bits)
    output_q = (x_q @ w_q) / scales_safe[np.newaxis, :]
    return float(np.mean((ground_truth - output_q) ** 2))


# =============================================================================
# Weight Extraction
# =============================================================================

def extract_gpt2_weights(model) -> Dict[str, np.ndarray]:
    """Extract projection weights from GPT-2."""
    weights = {}
    state = model.state_dict()
    d = model.config.n_embd

    for i in range(model.config.n_layer):
        p = f"transformer.h.{i}"
        c = state[f"{p}.attn.c_attn.weight"].numpy()
        weights[f"layer_{i}.q_proj"] = c[:, :d].copy()
        weights[f"layer_{i}.k_proj"] = c[:, d:2*d].copy()
        weights[f"layer_{i}.v_proj"] = c[:, 2*d:].copy()
        weights[f"layer_{i}.o_proj"] = state[f"{p}.attn.c_proj.weight"].numpy()
        weights[f"layer_{i}.up_proj"] = state[f"{p}.mlp.c_fc.weight"].numpy()
        weights[f"layer_{i}.down_proj"] = state[f"{p}.mlp.c_proj.weight"].numpy()
    return weights


def extract_llama_weights(model) -> Dict[str, np.ndarray]:
    """Extract projection weights from LLaMA-style model."""
    weights = {}
    for i in range(model.config.num_hidden_layers):
        layer = model.model.layers[i]
        weights[f"layer_{i}.q_proj"] = layer.self_attn.q_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.k_proj"] = layer.self_attn.k_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.v_proj"] = layer.self_attn.v_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.o_proj"] = layer.self_attn.o_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.gate_proj"] = layer.mlp.gate_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.up_proj"] = layer.mlp.up_proj.weight.detach().float().cpu().numpy()
        weights[f"layer_{i}.down_proj"] = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    return weights


# =============================================================================
# Experiment
# =============================================================================

@dataclass
class Result:
    model: str
    layer: int
    projection: str
    ab_ratio_mean: float
    ab_ratio_std: float
    split_best_alpha: float
    split_best_mse: float
    split_cov: float
    unified_best_alpha: float
    unified_best_mse: float
    unified_cov: float
    winner: str


def run_experiment(
    weights: Dict[str, np.ndarray],
    d_model: int,
    model_name: str,
    alpha_steps: int = 11,
    n_samples: int = 64,
    bits: int = 8,
    seed: int = 42,
) -> List[Result]:
    """Run SQ-Split vs SQ-Unified comparison."""

    np.random.seed(seed)
    alphas = np.linspace(0.0, 1.0, alpha_steps)
    results = []

    for name, W in weights.items():
        parts = name.split(".")
        layer_idx = int(parts[0].replace("layer_", ""))
        proj = parts[1]

        # Normalize to [in, out]
        if W.shape[0] > W.shape[1]:
            W = W.T
        in_f, out_f = W.shape

        # Generate activations
        X = np.random.randn(n_samples, in_f).astype(np.float32) / np.sqrt(d_model)

        # Compute statistics
        A = np.full(out_f, np.abs(X).max(), dtype=np.float32)
        B = np.maximum(np.abs(W).max(axis=0), 1e-8).astype(np.float32)
        ab = A / B

        # Sweep alpha
        split_mses, unified_mses = [], []
        for a in alphas:
            split_mses.append(compute_mse(X, W, sq_split(A, B, a), bits))
            unified_mses.append(compute_mse(X, W, sq_unified(A, B, a), bits))

        split_mses = np.array(split_mses)
        unified_mses = np.array(unified_mses)

        # Analyze
        split_best = np.argmin(split_mses)
        unified_best = np.argmin(unified_mses)

        results.append(Result(
            model=model_name,
            layer=layer_idx,
            projection=proj,
            ab_ratio_mean=float(np.mean(ab)),
            ab_ratio_std=float(np.std(ab)),
            split_best_alpha=float(alphas[split_best]),
            split_best_mse=float(split_mses[split_best]),
            split_cov=float(np.std(split_mses) / (np.mean(split_mses) + 1e-10)),
            unified_best_alpha=float(alphas[unified_best]),
            unified_best_mse=float(unified_mses[unified_best]),
            unified_cov=float(np.std(unified_mses) / (np.mean(unified_mses) + 1e-10)),
            winner="split" if split_mses[split_best] < unified_mses[unified_best] else "unified",
        ))

    return results


def summarize(results: List[Result]) -> Dict:
    """Compute summary statistics."""
    ab_ratios = [r.ab_ratio_mean for r in results]
    return {
        "n_projections": len(results),
        "ab_ratio_mean": np.mean(ab_ratios),
        "ab_ratio_std": np.std(ab_ratios),
        "pct_ab_gt_1": 100 * np.mean([r.ab_ratio_mean > 1 for r in results]),
        "split_avg_mse": np.mean([r.split_best_mse for r in results]),
        "split_avg_cov": np.mean([r.split_cov for r in results]),
        "split_avg_alpha": np.mean([r.split_best_alpha for r in results]),
        "unified_avg_mse": np.mean([r.unified_best_mse for r in results]),
        "unified_avg_cov": np.mean([r.unified_cov for r in results]),
        "unified_avg_alpha": np.mean([r.unified_best_alpha for r in results]),
        "split_wins": sum(1 for r in results if r.winner == "split"),
        "unified_wins": sum(1 for r in results if r.winner == "unified"),
    }


# =============================================================================
# Predefined Models
# =============================================================================

MODELS = {
    "gpt2": ("gpt2", "gpt2", 768),
    "gpt2-medium": ("gpt2-medium", "gpt2", 1024),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama", 2048),
    "smollm3": ("HuggingFaceTB/SmolLM3-3B", "llama", 2048),
}


def main():
    parser = argparse.ArgumentParser(description="Compare SQ-Split vs SQ-Unified scaling laws")
    parser.add_argument("--model", required=True, help="Model name or HuggingFace path")
    parser.add_argument("--type", choices=["gpt2", "llama"], help="Model type (auto-detected for known models)")
    parser.add_argument("--d-model", type=int, help="Model dimension (auto-detected for known models)")
    parser.add_argument("--alpha-steps", type=int, default=11, help="Number of alpha values")
    parser.add_argument("--samples", type=int, default=64, help="Calibration samples")
    parser.add_argument("--bits", type=int, default=8, help="Quantization bits")
    parser.add_argument("--output", type=str, help="Output JSON file")
    args = parser.parse_args()

    # Resolve model
    if args.model in MODELS:
        hf_name, model_type, d_model = MODELS[args.model]
    else:
        hf_name = args.model
        model_type = args.type or "llama"
        d_model = args.d_model or 2048

    print(f"Loading {hf_name}...")

    if model_type == "gpt2":
        model = GPT2LMHeadModel.from_pretrained(hf_name)
        weights = extract_gpt2_weights(model)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            hf_name, torch_dtype=torch.float16, trust_remote_code=True
        ).to(device)
        weights = extract_llama_weights(model)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Extracted {len(weights)} projections")

    # Run experiment
    start = time.time()
    results = run_experiment(weights, d_model, args.model, args.alpha_steps, args.samples, args.bits)
    elapsed = time.time() - start

    # Summarize
    summary = summarize(results)

    print(f"\n{'='*60}")
    print(f"Results for {args.model} ({elapsed:.1f}s)")
    print(f"{'='*60}")
    print(f"A/B Ratio: {summary['ab_ratio_mean']:.2f} ± {summary['ab_ratio_std']:.2f}")
    print(f"           {summary['pct_ab_gt_1']:.1f}% channels with A/B > 1")
    print(f"\nSQ-Split:   MSE={summary['split_avg_mse']:.2e}, CoV={summary['split_avg_cov']:.1%}, α*={summary['split_avg_alpha']:.2f}")
    print(f"SQ-Unified: MSE={summary['unified_avg_mse']:.2e}, CoV={summary['unified_avg_cov']:.1%}, α*={summary['unified_avg_alpha']:.2f}")
    print(f"\nWinner: Split={summary['split_wins']}, Unified={summary['unified_wins']}")
    print(f"Quality Ratio: {summary['unified_avg_mse']/summary['split_avg_mse']:.2f}x")
    print(f"Robustness Ratio: {summary['split_avg_cov']/summary['unified_avg_cov']:.2f}x")

    # Save
    if args.output:
        output = {"summary": summary, "results": [asdict(r) for r in results]}
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
