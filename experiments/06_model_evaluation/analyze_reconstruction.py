#!/usr/bin/env python3
"""Analyze ternary reconstruction quality to understand model collapse."""

import numpy as np
from pathlib import Path


def analyze_layer_reconstruction(weights_path: Path, layer_idx: int):
    """Analyze reconstruction quality for one layer."""
    layer_dir = weights_path / f"layer_{layer_idx}"

    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]

    results = []
    for proj_name in projs:
        W = np.load(layer_dir / f"{proj_name}.weight.npy")

        # Ternary quantization with 0.7 threshold (TernaryA style)
        abs_W = np.abs(W)
        threshold = 0.7 * np.mean(abs_W)

        # Quantize to ternary
        T = np.sign(W) * (abs_W >= threshold).astype(np.float32)

        # Global scale (TernaryA)
        global_scale = np.mean(abs_W)
        W_global = T * global_scale
        error_global = np.mean((W - W_global) ** 2)

        # Per-channel optimal scale (LSQ)
        out_features = W.shape[1]
        optimal_scales = np.zeros(out_features)
        for j in range(out_features):
            t = T[:, j]
            w = W[:, j]
            denom = np.sum(t * t)
            if denom > 0:
                optimal_scales[j] = np.sum(w * t) / denom
            else:
                optimal_scales[j] = 1e-8

        W_optimal = T * optimal_scales
        error_optimal = np.mean((W - W_optimal) ** 2)

        # Original weight statistics
        w_var = np.var(W)
        w_mean_abs = np.mean(np.abs(W))
        sparsity = np.mean(T == 0)

        # Relative errors
        rel_error_global = error_global / (w_var + 1e-8)
        rel_error_optimal = error_optimal / (w_var + 1e-8)

        results.append({
            'proj': proj_name,
            'shape': W.shape,
            'w_mean_abs': w_mean_abs,
            'sparsity': sparsity,
            'error_global': error_global,
            'error_optimal': error_optimal,
            'rel_global': rel_error_global,
            'rel_optimal': rel_error_optimal,
            'improvement': (1 - error_optimal / error_global) * 100 if error_global > 0 else 0,
        })

    return results


def main():
    weights_path = Path("weights/gpt2")

    print("=" * 80)
    print("TERNARY RECONSTRUCTION QUALITY ANALYSIS")
    print("=" * 80)

    total_error_global = 0
    total_error_optimal = 0
    total_var = 0

    for layer_idx in range(12):
        print(f"\n--- Layer {layer_idx} ---")
        results = analyze_layer_reconstruction(weights_path, layer_idx)

        for r in results:
            print(f"  {r['proj']:10s} shape={r['shape']} "
                  f"sparsity={r['sparsity']:.1%} "
                  f"rel_err_global={r['rel_global']:.4f} "
                  f"rel_err_optimal={r['rel_optimal']:.4f} "
                  f"improve={r['improvement']:.1f}%")

        # Accumulate for model-level stats
        for r in results:
            total_error_global += r['error_global'] * r['shape'][0] * r['shape'][1]
            total_error_optimal += r['error_optimal'] * r['shape'][0] * r['shape'][1]

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Compute model-level reconstruction quality
    # Compare with what's acceptable
    print(f"\nModel-level reconstruction error:")
    print(f"  With global scale: {total_error_global:.6f}")
    print(f"  With optimal scales: {total_error_optimal:.6f}")
    print(f"  Improvement: {(1 - total_error_optimal / total_error_global) * 100:.1f}%")

    # Compare against typical weight magnitudes
    # Load a sample weight to get magnitude
    sample_W = np.load(weights_path / "layer_0/q_proj.weight.npy")
    w_std = np.std(sample_W)

    print(f"\nWeight statistics (sample):")
    print(f"  std: {w_std:.4f}")
    print(f"  RMSE with global scale: {np.sqrt(total_error_global / (12 * 6 * 768 * 768)):.6f}")
    print(f"  RMSE with optimal scale: {np.sqrt(total_error_optimal / (12 * 6 * 768 * 768)):.6f}")
    print(f"  RMSE / std ratio (global): {np.sqrt(total_error_global / (12 * 6 * 768 * 768)) / w_std * 100:.1f}%")
    print(f"  RMSE / std ratio (optimal): {np.sqrt(total_error_optimal / (12 * 6 * 768 * 768)) / w_std * 100:.1f}%")

    # Key insight: relative reconstruction error
    # If error/variance is high, the quantization loses too much information
    print("\n" + "=" * 80)
    print("KEY INSIGHT")
    print("=" * 80)
    print("""
Ternary quantization reduces each weight to {-1, 0, +1} × scale.
This is fundamentally ~2 bits per weight.

For a model to function, the reconstruction error needs to be small
relative to the signal variance. High relative error = model collapse.

Typical threshold for acceptable quantization:
- INT8: ~0.1-1% relative error (works well)
- INT4: ~1-5% relative error (works for most models)
- Ternary: Often 30-50%+ relative error (frequently causes collapse)

Ternary quantization is primarily useful for:
1. Extremely overparameterized models (can absorb the error)
2. Models specifically trained with quantization-aware training
3. Inference where approximate results are acceptable
""")


if __name__ == "__main__":
    main()
