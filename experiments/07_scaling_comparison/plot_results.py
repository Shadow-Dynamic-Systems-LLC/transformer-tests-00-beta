#!/usr/bin/env python3
"""
Visualization utilities for SQ-Split vs SQ-Unified comparison results.

Generates:
1. Alpha sensitivity curves (MSE vs Alpha)
2. A/B ratio distributions
3. Model comparison bar charts
4. Robustness comparison

Usage:
    python plot_results.py results/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_results(results_dir: Path) -> Dict:
    """Load experiment results from directory."""
    summaries_path = results_dir / "model_summaries.json"
    if not summaries_path.exists():
        raise FileNotFoundError(f"No results found at {summaries_path}")

    with open(summaries_path) as f:
        summaries = json.load(f)

    return summaries


def plot_model_comparison(summaries: Dict, output_dir: Path):
    """Create bar chart comparing models."""
    models = list(summaries.keys())
    n_models = len(models)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Best MSE comparison
    ax = axes[0, 0]
    x = np.arange(n_models)
    width = 0.35
    split_mse = [summaries[m]["split_avg_best_mse"] for m in models]
    unified_mse = [summaries[m]["unified_avg_best_mse"] for m in models]

    ax.bar(x - width/2, split_mse, width, label="SQ-Split", color="#2ecc71")
    ax.bar(x + width/2, unified_mse, width, label="SQ-Unified", color="#3498db")
    ax.set_ylabel("Average Best MSE")
    ax.set_title("Quality: Best MSE at Optimal α")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_yscale("log")

    # 2. Robustness (CoV) comparison
    ax = axes[0, 1]
    split_cov = [summaries[m]["split_avg_cov"] * 100 for m in models]
    unified_cov = [summaries[m]["unified_avg_cov"] * 100 for m in models]

    ax.bar(x - width/2, split_cov, width, label="SQ-Split", color="#2ecc71")
    ax.bar(x + width/2, unified_cov, width, label="SQ-Unified", color="#3498db")
    ax.set_ylabel("Coefficient of Variation (%)")
    ax.set_title("Robustness: MSE Sensitivity to α")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()

    # 3. Optimal alpha distribution
    ax = axes[1, 0]
    split_alpha = [summaries[m]["split_optimal_alpha_mean"] for m in models]
    split_alpha_std = [summaries[m]["split_optimal_alpha_std"] for m in models]
    unified_alpha = [summaries[m]["unified_optimal_alpha_mean"] for m in models]
    unified_alpha_std = [summaries[m]["unified_optimal_alpha_std"] for m in models]

    ax.bar(x - width/2, split_alpha, width, yerr=split_alpha_std,
           label="SQ-Split", color="#2ecc71", capsize=5)
    ax.bar(x + width/2, unified_alpha, width, yerr=unified_alpha_std,
           label="SQ-Unified", color="#3498db", capsize=5)
    ax.set_ylabel("Optimal α")
    ax.set_title("Optimal Alpha Values")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.1)

    # 4. A/B ratio statistics
    ax = axes[1, 1]
    ab_mean = [summaries[m]["ab_ratio_global_mean"] for m in models]
    ab_std = [summaries[m]["ab_ratio_global_std"] for m in models]
    ab_gt1 = [summaries[m]["pct_ab_gt_1"] for m in models]

    color = "#e74c3c"
    ax.bar(x, ab_mean, width*2, yerr=ab_std, color=color, alpha=0.7, capsize=5)
    ax.set_ylabel("A/B Ratio (mean ± std)", color=color)
    ax.tick_params(axis="y", labelcolor=color)
    ax.set_xticks(x)
    ax.set_xticklabels(models)

    ax2 = ax.twinx()
    ax2.plot(x, ab_gt1, "ko-", linewidth=2, markersize=8)
    ax2.set_ylabel("% channels with A/B > 1", color="black")
    ax.set_title("A/B Ratio Distribution")

    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {output_dir / 'model_comparison.png'}")
    plt.close()


def plot_wins_breakdown(summaries: Dict, output_dir: Path):
    """Create pie charts showing which method wins per model."""
    models = list(summaries.keys())
    n_models = len(models)

    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    colors = ["#2ecc71", "#3498db"]  # Split, Unified

    for ax, model in zip(axes, models):
        s = summaries[model]
        wins = [s["split_wins"], s["unified_wins"]]
        labels = [f"SQ-Split\n({wins[0]})", f"SQ-Unified\n({wins[1]})"]

        ax.pie(wins, labels=labels, colors=colors, autopct="%1.0f%%",
               startangle=90, textprops={"fontsize": 10})
        ax.set_title(f"{model}\n({s['n_projections']} projections)")

    plt.suptitle("Method Wins by Projection", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "wins_breakdown.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {output_dir / 'wins_breakdown.png'}")
    plt.close()


def plot_robustness_vs_quality(summaries: Dict, output_dir: Path):
    """Create scatter plot of robustness vs quality trade-off."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for model, s in summaries.items():
        # SQ-Split point
        ax.scatter(s["split_avg_cov"] * 100, s["split_avg_best_mse"],
                   s=200, marker="^", label=f"{model} (Split)", alpha=0.8)

        # SQ-Unified point
        ax.scatter(s["unified_avg_cov"] * 100, s["unified_avg_best_mse"],
                   s=200, marker="o", label=f"{model} (Unified)", alpha=0.8)

        # Connect them
        ax.plot([s["split_avg_cov"] * 100, s["unified_avg_cov"] * 100],
                [s["split_avg_best_mse"], s["unified_avg_best_mse"]],
                "k--", alpha=0.3)

    ax.set_xlabel("Coefficient of Variation (%) - Lower = More Robust", fontsize=12)
    ax.set_ylabel("Average Best MSE - Lower = Better Quality", fontsize=12)
    ax.set_title("Quality vs Robustness Trade-off", fontsize=14)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # Add quadrant labels
    ax.axhline(y=ax.get_ylim()[0] * 10, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(x=50, color="gray", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / "quality_vs_robustness.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {output_dir / 'quality_vs_robustness.png'}")
    plt.close()


def generate_plots(results_dir: Path):
    """Generate all plots from experiment results."""
    if not HAS_MATPLOTLIB:
        print("ERROR: matplotlib required for plotting")
        print("Install with: uv pip install matplotlib")
        return

    results_dir = Path(results_dir)
    summaries = load_results(results_dir)

    print(f"\nGenerating plots for {len(summaries)} models...")

    plot_model_comparison(summaries, results_dir)
    plot_wins_breakdown(summaries, results_dir)
    plot_robustness_vs_quality(summaries, results_dir)

    print("\nAll plots generated!")


def main():
    parser = argparse.ArgumentParser(description="Generate visualization plots")
    parser.add_argument(
        "results_dir",
        type=str,
        help="Directory containing experiment results"
    )

    args = parser.parse_args()

    if not HAS_MATPLOTLIB:
        print("ERROR: matplotlib is required")
        print("Install with: uv pip install matplotlib")
        return 1

    generate_plots(Path(args.results_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
