#!/usr/bin/env python3
"""
Test vector alpha hypothesis on TinyLlama-1.1B weights.

Validates whether the pattern discovered on GPT-2 (97.1% improvement)
generalizes to Llama 2 architecture with GQA, RMSNorm, and SwiGLU.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def uniform_symmetric_quantize(x, bits=8):
    """Quantize tensor to uniform symmetric k-bit representation."""
    q_max = 2**(bits-1) - 1
    scale = np.abs(x).max() / q_max
    if scale < 1e-8:
        return x, scale
    x_q = np.round(x / scale).clip(-q_max, q_max)
    x_dq = x_q * scale
    return x_dq, scale

def quantize_on_grid(x, grid_scale, bits=8):
    """Quantize on a FIXED grid (shared across channels), with clipping."""
    q_max = 2**(bits-1) - 1
    x_q = np.round(x / grid_scale).clip(-q_max, q_max)
    return x_q * grid_scale

def test_vector_alpha_on_projection(weights, projection_name, layer_idx):
    """
    Test vector alpha on a single projection layer.

    Args:
        weights: Weight matrix [in_features, out_features]
        projection_name: Name of projection (e.g., "q_proj")
        layer_idx: Layer index

    Returns:
        Dictionary with results
    """
    in_features, out_features = weights.shape

    # Generate realistic activations
    np.random.seed(42 + layer_idx)
    batch_size = 128
    activations = np.random.randn(batch_size, in_features).astype(np.float32)

    # Normalize activations (typical for transformer layers after normalization)
    activations = activations / np.sqrt(in_features)

    # Compute ground truth output
    ground_truth = activations @ weights

    # Global statistics
    A = np.abs(activations).max()
    B_per_channel = np.abs(weights).max(axis=0)  # [out_features]

    # Test vector alpha (per-channel optimization)
    alpha_candidates = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    best_alpha_per_channel = np.zeros(out_features)
    mse_per_channel_before = np.zeros(out_features)
    mse_per_channel_after = np.zeros(out_features)
    ab_ratios = np.zeros(out_features)

    # Corrected objective (mirrors the fixed Rust calibration):
    # - activations quantized ONCE on their own unscaled grid
    # - scaled weight columns W_j * s quantized on a grid SHARED across all
    #   channels (from the global weight max), so alpha genuinely trades
    #   resolution against clipping
    # - the product is divided back by s to estimate the unscaled output
    #
    # NOTE: a previous version scaled X/s and W*s and quantized each on its
    # own max-derived grid. That scheme is scale-invariant (s cancels
    # exactly), so any per-channel "improvement" it measured was noise.
    q_max = 2**(8-1) - 1
    x_q, _ = uniform_symmetric_quantize(activations, bits=8)
    w_grid = max(np.abs(weights).max(), 1e-8) / q_max

    for j in range(out_features):
        B_j = B_per_channel[j]
        ab_ratio = A / B_j if B_j > 1e-8 else 0.0
        ab_ratios[j] = ab_ratio

        # Baseline: α = 0.5 (scalar alpha midpoint)
        scale_baseline = (A / B_j) ** 0.5 if B_j > 1e-8 else 1.0
        w_scaled_baseline = weights[:, j:j+1] * scale_baseline
        w_q_baseline = quantize_on_grid(w_scaled_baseline, w_grid)

        output_baseline = (x_q @ w_q_baseline).flatten() / scale_baseline
        mse_baseline = np.mean((ground_truth[:, j] - output_baseline) ** 2)
        mse_per_channel_before[j] = mse_baseline

        # Optimize alpha for this channel
        best_mse = mse_baseline
        best_alpha = 0.5

        for alpha in alpha_candidates:
            scale = (A / B_j) ** alpha if B_j > 1e-8 else 1.0
            w_scaled = weights[:, j:j+1] * scale
            w_q = quantize_on_grid(w_scaled, w_grid)

            output = (x_q @ w_q).flatten() / scale
            mse = np.mean((ground_truth[:, j] - output) ** 2)

            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha

        best_alpha_per_channel[j] = best_alpha
        mse_per_channel_after[j] = best_mse

    # Aggregate results
    total_mse_before = mse_per_channel_before.sum()
    total_mse_after = mse_per_channel_after.sum()
    improvement = (total_mse_before - total_mse_after) / total_mse_before * 100

    # Count alpha distribution
    alpha_zero_count = np.sum(best_alpha_per_channel == 0.0)
    alpha_nonzero_count = np.sum(best_alpha_per_channel > 0.0)

    return {
        'layer': layer_idx,
        'projection': projection_name,
        'channels': out_features,
        'mse_before': total_mse_before,
        'mse_after': total_mse_after,
        'improvement_pct': improvement,
        'alpha_zero_count': alpha_zero_count,
        'alpha_nonzero_count': alpha_nonzero_count,
        'alpha_zero_pct': alpha_zero_count / out_features * 100,
        'ab_ratio_mean': ab_ratios.mean(),
        'ab_ratio_std': ab_ratios.std(),
        'ab_ratio_min': ab_ratios.min(),
        'ab_ratio_max': ab_ratios.max(),
        'per_channel_alphas': best_alpha_per_channel,
        'per_channel_ab_ratios': ab_ratios,
    }

def main():
    print("=" * 80)
    print("Vector Alpha Hypothesis Test: TinyLlama-1.1B")
    print("=" * 80)

    # Read weights index
    index_df = pd.read_csv('tinyllama_weights_index.csv')

    results = []
    all_per_channel_data = []

    for idx, row in index_df.iterrows():
        layer_idx = row['layer']
        component = row['component']
        filename = row['file']

        print(f"\n[{idx+1}/{len(index_df)}] Testing Layer {layer_idx} - {component}...")

        # Load weights
        weights = np.load(filename)
        print(f"  Shape: {weights.shape}")

        # Test vector alpha
        result = test_vector_alpha_on_projection(weights, component, layer_idx)

        print(f"  MSE Before: {result['mse_before']:.4f}")
        print(f"  MSE After:  {result['mse_after']:.4f}")
        print(f"  Improvement: {result['improvement_pct']:.1f}%")
        print(f"  α=0 channels: {result['alpha_zero_count']}/{result['channels']} ({result['alpha_zero_pct']:.2f}%)")
        print(f"  A/B ratio: mean={result['ab_ratio_mean']:.2f}, std={result['ab_ratio_std']:.2f}")

        results.append({
            'layer': layer_idx,
            'projection': component,
            'channels': result['channels'],
            'mse_before': result['mse_before'],
            'mse_after': result['mse_after'],
            'improvement_pct': result['improvement_pct'],
            'alpha_zero_pct': result['alpha_zero_pct'],
            'ab_ratio_mean': result['ab_ratio_mean'],
            'ab_ratio_std': result['ab_ratio_std'],
        })

        # Save per-channel details
        per_channel_df = pd.DataFrame({
            'channel': range(result['channels']),
            'alpha': result['per_channel_alphas'],
            'ab_ratio': result['per_channel_ab_ratios'],
        })
        per_channel_df['layer'] = layer_idx
        per_channel_df['projection'] = component
        all_per_channel_data.append(per_channel_df)

    # Save summary results
    results_df = pd.DataFrame(results)
    results_df.to_csv('tinyllama_vector_alpha_results.csv', index=False)
    print("\n" + "=" * 80)
    print("Summary Results")
    print("=" * 80)
    print(results_df.to_string(index=False))

    # Overall statistics
    avg_improvement = results_df['improvement_pct'].mean()
    avg_alpha_zero_pct = results_df['alpha_zero_pct'].mean()
    total_channels = results_df['channels'].sum()

    print("\n" + "=" * 80)
    print("Overall Statistics")
    print("=" * 80)
    print(f"Average improvement: {avg_improvement:.1f}%")
    print(f"Average α=0 percentage: {avg_alpha_zero_pct:.2f}%")
    print(f"Total channels tested: {total_channels:,}")
    print(f"Layers tested: {results_df['layer'].nunique()}")
    print(f"Projections per layer: {len(results_df) // results_df['layer'].nunique()}")

    # Save per-channel details
    all_per_channel_df = pd.concat(all_per_channel_data, ignore_index=True)
    all_per_channel_df.to_csv('tinyllama_per_channel_results.csv', index=False)
    print(f"\n✓ Saved summary to tinyllama_vector_alpha_results.csv")
    print(f"✓ Saved per-channel details to tinyllama_per_channel_results.csv")

    # Compare to GPT-2 results
    print("\n" + "=" * 80)
    print("Comparison to GPT-2")
    print("=" * 80)
    print(f"GPT-2 (124M):    97.1% average improvement, 99.97% channels α=0")
    print(f"TinyLlama (1.1B): {avg_improvement:.1f}% average improvement, {avg_alpha_zero_pct:.2f}% channels α=0")

    if avg_improvement > 90:
        print("\n✓ VALIDATED: Similar pattern observed on Llama 2 architecture!")
    elif avg_improvement > 70:
        print("\n⚠ PARTIAL: Good improvement but different magnitude than GPT-2")
    else:
        print("\n✗ DIVERGENT: Pattern does not generalize well to Llama 2")

if __name__ == "__main__":
    main()
