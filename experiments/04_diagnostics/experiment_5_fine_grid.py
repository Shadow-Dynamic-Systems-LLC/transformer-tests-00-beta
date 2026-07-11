#!/usr/bin/env python3
"""
Experiment 5: Fine-Grained Grid Near Zero

Question: Is α=0 a sharp optimum or just the closest grid point?
Test 100 random α=0 channels with finer steps: [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1]
"""

import numpy as np
import pandas as pd
from collections import defaultdict

def uniform_symmetric_quantize(x, bits=8):
    """Simple uniform symmetric quantization"""
    qmax = 2**(bits - 1) - 1
    scale = np.abs(x).max() / qmax
    if scale == 0:
        scale = 1e-8
    x_q = np.round(x / scale).clip(-qmax, qmax).astype(np.int32)
    x_dq = x_q.astype(np.float32) * scale
    return x_dq

def quantize_on_grid(x, grid_scale, bits=8):
    """Quantize on a FIXED grid (shared across channels), with clipping."""
    qmax = 2**(bits - 1) - 1
    x_q = np.round(x / grid_scale).clip(-qmax, qmax).astype(np.int32)
    return x_q.astype(np.float32) * grid_scale

def calculate_mse_single_channel(x, w_column, a_global, b_j, alpha, w_global_max):
    """Calculate MSE for a single output channel with given alpha.

    Mirrors the corrected Rust calibration objective: activations are
    quantized on their own (unscaled) grid; the scaled weight column
    W_j * s is quantized on a grid SHARED across all channels (derived
    from the global weight max), so alpha genuinely trades resolution
    against clipping. The product is divided back by s so it estimates
    the unscaled ground truth.

    NOTE: A previous version quantized the scaled column on its own max
    grid and never divided the product back by s — the error term was
    then proportional to |1 - s|, which made alpha=0 win for every
    channel. The "alpha=0 is a true optimum" conclusion drawn from that
    version is an artifact and must be re-evaluated.
    """
    scale_j = (a_global / b_j) ** alpha
    qmax = 2**(8 - 1) - 1  # 8-bit: 127

    # Scale weight column
    w_scaled = w_column * scale_j

    # Quantize: x on its own grid, w on the shared (global-weight-max) grid
    x_q = uniform_symmetric_quantize(x)
    w_q_column = quantize_on_grid(w_scaled, max(w_global_max, 1e-8) / qmax)

    # Compute output for this channel and undo the pre-scaling
    original = x @ w_column
    quantized = (x_q @ w_q_column) / scale_j

    # MSE
    mse = np.mean((original - quantized) ** 2)
    return np.sqrt(mse)

def main():
    print("=" * 70)
    print("EXPERIMENT 5: FINE-GRAINED GRID NEAR ZERO")
    print("=" * 70)
    print("Question: Is α=0 a true optimum or grid artifact?\n")

    # Test on Layer 0 FFN (has most channels, mix of zero and non-zero)
    layer_file = "gpt2_layer0_c_fc"
    layer_name = "Layer 0 FFN Up-Projection"

    print(f"Testing layer: {layer_name}")
    print(f"Loading weights from {layer_file}.npy...")

    # Load data
    w = np.load(f"{layer_file}.npy")
    df = pd.read_csv(f"{layer_file}_vector_alpha.csv")

    # Generate activations (same as in main test)
    batch_size = 128
    x = np.random.normal(0.0, 1.0, (batch_size, w.shape[0])).astype(np.float32)

    a_global = np.abs(x).max()
    b_per_output = np.abs(w).max(axis=0)

    print(f"Weight shape: {w.shape}")
    print(f"Activations shape: {x.shape}")
    print(f"A_global: {a_global:.3f}\n")

    # Select 100 random α=0 channels
    zero_channels = df[df['optimal_alpha'] == 0]['channel'].values

    # Sample size (up to 100)
    n_sample = min(100, len(zero_channels))
    np.random.seed(42)
    sampled_channels = np.random.choice(zero_channels, size=n_sample, replace=False)

    print(f"Testing {n_sample} random α=0 channels")
    print(f"A/B ratio range for sampled channels: "
          f"[{df.loc[sampled_channels, 'ab_ratio'].min():.2f}, "
          f"{df.loc[sampled_channels, 'ab_ratio'].max():.2f}]")
    print(f"Mean A/B: {df.loc[sampled_channels, 'ab_ratio'].mean():.2f}\n")

    # Fine-grained alpha candidates
    fine_alphas = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1]

    print(f"Testing α values: {fine_alphas}\n")
    print("Running fine-grained optimization...")

    results = []
    improved_count = 0
    optimal_alpha_dist = defaultdict(int)

    for idx, channel in enumerate(sampled_channels):
        if (idx + 1) % 25 == 0:
            print(f"  Progress: {idx + 1}/{n_sample}")

        b_j = b_per_output[channel]
        w_column = w[:, channel]

        # Test each alpha
        mse_values = []
        for alpha in fine_alphas:
            mse = calculate_mse_single_channel(
                x, w_column, a_global, b_j, alpha, np.abs(w).max()
            )
            mse_values.append(mse)

        # Find best
        best_idx = np.argmin(mse_values)
        best_alpha = fine_alphas[best_idx]
        best_mse = mse_values[best_idx]
        baseline_mse = mse_values[0]  # α=0

        optimal_alpha_dist[best_alpha] += 1

        if best_alpha != 0.0:
            improved_count += 1

        results.append({
            'channel': channel,
            'ab_ratio': df.loc[channel, 'ab_ratio'],
            'baseline_mse': baseline_mse,
            'best_alpha': best_alpha,
            'best_mse': best_mse,
            'improvement_pct': ((baseline_mse - best_mse) / baseline_mse * 100) if baseline_mse > 0 else 0,
            'mse_at_0.01': mse_values[1],
            'mse_at_0.05': mse_values[5],
        })

    results_df = pd.DataFrame(results)

    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}\n")

    print(f"Channels tested: {n_sample}")
    print(f"Channels that improved with α>0: {improved_count} ({100*improved_count/n_sample:.1f}%)")
    print(f"Channels that stayed at α=0: {n_sample - improved_count} ({100*(n_sample-improved_count)/n_sample:.1f}%)\n")

    print("Optimal α distribution:")
    for alpha in fine_alphas:
        count = optimal_alpha_dist[alpha]
        print(f"  α={alpha:.2f}: {count:3d} channels ({100*count/n_sample:5.1f}%)")

    if improved_count > 0:
        print(f"\nChannels that improved (α>0):")
        improved = results_df[results_df['best_alpha'] > 0].sort_values('improvement_pct', ascending=False)
        print(improved[['channel', 'ab_ratio', 'best_alpha', 'baseline_mse', 'best_mse', 'improvement_pct']].head(10).to_string(index=False))

        print(f"\nImprovement statistics:")
        print(f"  Mean improvement: {improved['improvement_pct'].mean():.3f}%")
        print(f"  Max improvement: {improved['improvement_pct'].max():.3f}%")
        print(f"  Median improvement: {improved['improvement_pct'].median():.3f}%")

        # Check correlation with A/B ratio
        low_ab = improved[improved['ab_ratio'] < 5.0]
        high_ab = improved[improved['ab_ratio'] >= 5.0]
        print(f"\nA/B ratio analysis of improved channels:")
        print(f"  Low A/B (<5): {len(low_ab)} channels, avg improvement {low_ab['improvement_pct'].mean():.3f}%")
        print(f"  High A/B (≥5): {len(high_ab)} channels, avg improvement {high_ab['improvement_pct'].mean():.3f}%")

    # Export results
    results_df.to_csv("experiment_5_fine_grid_results.csv", index=False)
    print(f"\n✓ Detailed results exported to experiment_5_fine_grid_results.csv")

    print(f"\n{'=' * 70}")
    print("INTERPRETATION")
    print(f"{'=' * 70}\n")

    if improved_count < n_sample * 0.05:  # Less than 5% improved
        print("✅ α=0 IS A TRUE OPTIMUM (not grid artifact)")
        print(f"   - {100*(n_sample-improved_count)/n_sample:.1f}% of channels stay at α=0 with fine grid")
        print("   - The coarse grid (0.1 steps) was sufficient")
        print("   - GPT-2 genuinely prefers α=0 for activations >> weights")
    elif improved_count < n_sample * 0.2:  # 5-20% improved
        print("⚠️  MIXED RESULTS")
        print(f"   - {100*improved_count/n_sample:.1f}% of channels improve with finer α")
        print("   - Suggests some sensitivity to grid resolution")
        print("   - May benefit from adaptive α in [0.0, 0.05] range")
    else:  # > 20% improved
        print("❌ GRID ARTIFACT DETECTED")
        print(f"   - {100*improved_count/n_sample:.1f}% of channels improve with finer α")
        print("   - The 0.1 step grid was too coarse")
        print("   - True optimum is likely in [0.0, 0.05] range, not exactly 0.0")

    print("\nConclusion:")
    if improved_count < n_sample * 0.05:
        print("The 97% improvement from vector α is REAL and driven by:")
        print("  1. Using α=0 (not α=0.5) when A/B >> 1  [dominant effect]")
        print("  2. Using α>0 for rare A/B≈1 outliers     [marginal effect]")
    else:
        print("The coarse grid may have underestimated the benefit.")
        print(f"Recommend re-running with finer grid: α ∈ [0.0, 0.01, 0.02, ..., 0.1]")

if __name__ == "__main__":
    main()
