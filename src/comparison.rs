//! Comparative Analysis of SQ-Split vs SQ-Unified
//!
//! This module provides comprehensive comparison between the two scaling families,
//! surfacing functional differences, performance characteristics, and quality metrics.

use crate::evaluation::{evaluate_scaling_family, ScalingVariant};
use crate::data_generation::{generate_channel_batch, GenerationMode};
use crate::scaling::{sq_split, sq_unified};
use ndarray::{Array2, Axis};
use std::time::Instant;

/// Comparison metrics between SQ-Split and SQ-Unified
#[derive(Debug, Clone)]
pub struct ComparisonMetrics {
    pub alpha: f32,

    // Quality metrics
    pub mse_split: f32,
    pub mse_unified: f32,
    pub mse_ratio: f32,  // unified/split
    pub winner: ScalingVariant,

    // Dynamic range metrics
    pub max_x_split: f32,
    pub max_x_unified: f32,
    pub max_w_split: f32,
    pub max_w_unified: f32,
    pub range_balance_split: f32,  // max_x / max_w
    pub range_balance_unified: f32,

    // Scale distribution metrics
    pub scale_mean_split: f32,
    pub scale_std_split: f32,
    pub scale_mean_unified: f32,
    pub scale_std_unified: f32,
    pub scale_range_ratio: f32,  // (max-min) ratio

    // Performance metrics
    pub time_split_ns: u64,
    pub time_unified_ns: u64,
}

/// Detailed comparison report
#[derive(Debug, Clone)]
pub struct ComparisonReport {
    pub metrics: Vec<ComparisonMetrics>,
    pub best_alpha_split: f32,
    pub best_alpha_unified: f32,
    pub best_mse_split: f32,
    pub best_mse_unified: f32,
    pub alpha_sensitivity_split: f32,  // std of MSE across alphas
    pub alpha_sensitivity_unified: f32,
    pub split_wins: usize,
    pub unified_wins: usize,
}

/// Compare SQ-Split and SQ-Unified across multiple alpha values
///
/// # Arguments
/// * `x` - Activation matrix
/// * `w` - Weight matrix
/// * `alpha_grid` - Alpha values to test
/// * `bits` - Quantization bit-width
///
/// # Returns
/// Detailed comparison metrics for each alpha
pub fn compare_scaling_families(
    x: &Array2<f32>,
    w: &Array2<f32>,
    alpha_grid: &[f32],
    bits: u8,
) -> ComparisonReport {
    let mut metrics = Vec::new();
    let mut split_wins = 0;
    let mut unified_wins = 0;

    // Compute per-channel maxima once
    let eps = 1e-8;
    let y = x.dot(w);
    let a = y.map_axis(Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });
    let b = w.map_axis(Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });

    for &alpha in alpha_grid {
        // Benchmark SQ-Split
        let start = Instant::now();
        let scales_split = sq_split(&a, &b, alpha);
        let time_split_ns = start.elapsed().as_nanos() as u64;

        // Benchmark SQ-Unified
        let start = Instant::now();
        let scales_unified = sq_unified(&a, &b, alpha);
        let time_unified_ns = start.elapsed().as_nanos() as u64;

        // Evaluate both
        let results_split = evaluate_scaling_family(x, w, &[alpha], bits, ScalingVariant::Split);
        let results_unified = evaluate_scaling_family(x, w, &[alpha], bits, ScalingVariant::Unified);

        let mse_split = results_split.mse_error[0];
        let mse_unified = results_unified.mse_error[0];

        // Determine winner
        let winner = if mse_split < mse_unified {
            split_wins += 1;
            ScalingVariant::Split
        } else {
            unified_wins += 1;
            ScalingVariant::Unified
        };

        // Scale statistics
        let scale_mean_split = scales_split.mean().unwrap();
        let scale_std_split = scales_split.mapv(|v| (v - scale_mean_split).powi(2)).mean().unwrap().sqrt();
        let scale_mean_unified = scales_unified.mean().unwrap();
        let scale_std_unified = scales_unified.mapv(|v| (v - scale_mean_unified).powi(2)).mean().unwrap().sqrt();

        let scale_min_split = scales_split.iter().cloned().fold(f32::INFINITY, f32::min);
        let scale_max_split = scales_split.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let scale_min_unified = scales_unified.iter().cloned().fold(f32::INFINITY, f32::min);
        let scale_max_unified = scales_unified.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let scale_range_ratio = if scale_max_unified - scale_min_unified > 0.0 {
            (scale_max_split - scale_min_split) / (scale_max_unified - scale_min_unified)
        } else {
            1.0
        };

        metrics.push(ComparisonMetrics {
            alpha,
            mse_split,
            mse_unified,
            mse_ratio: mse_unified / mse_split.max(eps),
            winner,
            max_x_split: results_split.max_x_prime[0],
            max_x_unified: results_unified.max_x_prime[0],
            max_w_split: results_split.max_w_prime[0],
            max_w_unified: results_unified.max_w_prime[0],
            range_balance_split: results_split.max_x_prime[0] / results_split.max_w_prime[0].max(eps),
            range_balance_unified: results_unified.max_x_prime[0] / results_unified.max_w_prime[0].max(eps),
            scale_mean_split,
            scale_std_split,
            scale_mean_unified,
            scale_std_unified,
            scale_range_ratio,
            time_split_ns,
            time_unified_ns,
        });
    }

    // Find best alpha for each
    let (best_alpha_split, best_mse_split) = metrics
        .iter()
        .min_by(|a, b| a.mse_split.partial_cmp(&b.mse_split).unwrap())
        .map(|m| (m.alpha, m.mse_split))
        .unwrap();

    let (best_alpha_unified, best_mse_unified) = metrics
        .iter()
        .min_by(|a, b| a.mse_unified.partial_cmp(&b.mse_unified).unwrap())
        .map(|m| (m.alpha, m.mse_unified))
        .unwrap();

    // Calculate alpha sensitivity (how much MSE varies with alpha)
    let mse_split_values: Vec<f32> = metrics.iter().map(|m| m.mse_split).collect();
    let mse_unified_values: Vec<f32> = metrics.iter().map(|m| m.mse_unified).collect();

    let mean_split = mse_split_values.iter().sum::<f32>() / mse_split_values.len() as f32;
    let mean_unified = mse_unified_values.iter().sum::<f32>() / mse_unified_values.len() as f32;

    let alpha_sensitivity_split = (mse_split_values.iter()
        .map(|&v| (v - mean_split).powi(2))
        .sum::<f32>() / mse_split_values.len() as f32)
        .sqrt();

    let alpha_sensitivity_unified = (mse_unified_values.iter()
        .map(|&v| (v - mean_unified).powi(2))
        .sum::<f32>() / mse_unified_values.len() as f32)
        .sqrt();

    ComparisonReport {
        metrics,
        best_alpha_split,
        best_alpha_unified,
        best_mse_split,
        best_mse_unified,
        alpha_sensitivity_split,
        alpha_sensitivity_unified,
        split_wins,
        unified_wins,
    }
}

/// Analyze behavior across different data distributions
#[derive(Debug, Clone)]
pub struct DistributionAnalysis {
    pub distribution: String,
    pub split_avg_mse: f32,
    pub unified_avg_mse: f32,
    pub split_best_alpha: f32,
    pub unified_best_alpha: f32,
    pub winner: ScalingVariant,
    pub advantage_ratio: f32,  // How much better the winner is
}

/// Compare across different data distributions
pub fn compare_distributions(
    batch_size: usize,
    dim_in: usize,
    dim_out: usize,
    alpha_grid: &[f32],
    bits: u8,
    n_trials: usize,
) -> Vec<DistributionAnalysis> {
    let distributions = vec![
        ("Gaussian N(0,1)", GenerationMode::Gaussian),
        ("Mixed Gaussian", GenerationMode::GaussianMixed),
    ];

    let mut results = Vec::new();

    for (name, mode) in distributions {
        let mut split_mses = Vec::new();
        let mut unified_mses = Vec::new();
        let mut split_best_alphas = Vec::new();
        let mut unified_best_alphas = Vec::new();

        for trial in 0..n_trials {
            let (x, w) = generate_channel_batch(batch_size, dim_in, dim_out, mode, Some(trial as u64));
            let report = compare_scaling_families(&x, &w, alpha_grid, bits);

            split_mses.push(report.best_mse_split);
            unified_mses.push(report.best_mse_unified);
            split_best_alphas.push(report.best_alpha_split);
            unified_best_alphas.push(report.best_alpha_unified);
        }

        let split_avg = split_mses.iter().sum::<f32>() / split_mses.len() as f32;
        let unified_avg = unified_mses.iter().sum::<f32>() / unified_mses.len() as f32;
        let split_alpha_avg = split_best_alphas.iter().sum::<f32>() / split_best_alphas.len() as f32;
        let unified_alpha_avg = unified_best_alphas.iter().sum::<f32>() / unified_best_alphas.len() as f32;

        let (winner, advantage_ratio) = if split_avg < unified_avg {
            (ScalingVariant::Split, unified_avg / split_avg)
        } else {
            (ScalingVariant::Unified, split_avg / unified_avg)
        };

        results.push(DistributionAnalysis {
            distribution: name.to_string(),
            split_avg_mse: split_avg,
            unified_avg_mse: unified_avg,
            split_best_alpha: split_alpha_avg,
            unified_best_alpha: unified_alpha_avg,
            winner,
            advantage_ratio,
        });
    }

    results
}

/// Analyze alpha sensitivity in detail
#[derive(Debug, Clone)]
pub struct AlphaSensitivity {
    pub variant: ScalingVariant,
    pub alpha_values: Vec<f32>,
    pub mse_values: Vec<f32>,
    pub min_mse: f32,
    pub max_mse: f32,
    pub optimal_alpha: f32,
    pub mse_range: f32,
    pub coefficient_of_variation: f32,  // std/mean
}

/// Analyze how sensitive each method is to alpha choice
pub fn analyze_alpha_sensitivity(
    x: &Array2<f32>,
    w: &Array2<f32>,
    alpha_grid: &[f32],
    bits: u8,
) -> (AlphaSensitivity, AlphaSensitivity) {
    let report = compare_scaling_families(x, w, alpha_grid, bits);

    let split_mses: Vec<f32> = report.metrics.iter().map(|m| m.mse_split).collect();
    let unified_mses: Vec<f32> = report.metrics.iter().map(|m| m.mse_unified).collect();
    let alphas: Vec<f32> = report.metrics.iter().map(|m| m.alpha).collect();

    let make_sensitivity = |variant: ScalingVariant, mses: &[f32]| {
        let min_mse = mses.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_mse = mses.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mean_mse = mses.iter().sum::<f32>() / mses.len() as f32;
        let std_mse = (mses.iter().map(|&v| (v - mean_mse).powi(2)).sum::<f32>() / mses.len() as f32).sqrt();

        let optimal_idx = mses.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
            .unwrap();

        AlphaSensitivity {
            variant,
            alpha_values: alphas.clone(),
            mse_values: mses.to_vec(),
            min_mse,
            max_mse,
            optimal_alpha: alphas[optimal_idx],
            mse_range: max_mse - min_mse,
            coefficient_of_variation: std_mse / mean_mse,
        }
    };

    (
        make_sensitivity(ScalingVariant::Split, &split_mses),
        make_sensitivity(ScalingVariant::Unified, &unified_mses),
    )
}

/// Print comprehensive comparison report
pub fn print_comparison_report(report: &ComparisonReport) {
    println!("\n{}", "=".repeat(80));
    println!("SQ-SPLIT vs SQ-UNIFIED: Comprehensive Comparison");
    println!("{}", "=".repeat(80));

    println!("\n📊 OVERALL RESULTS");
    println!("{}", "-".repeat(80));
    println!("  Split wins:    {} / {}", report.split_wins, report.metrics.len());
    println!("  Unified wins:  {} / {}", report.unified_wins, report.metrics.len());
    println!();
    println!("  Best SQ-Split:   α = {:.3}, MSE = {:.6}", report.best_alpha_split, report.best_mse_split);
    println!("  Best SQ-Unified: α = {:.3}, MSE = {:.6}", report.best_alpha_unified, report.best_mse_unified);
    println!();
    println!("  Alpha Sensitivity:");
    println!("    Split:   σ(MSE) = {:.6} (CoV: {:.2}%)",
             report.alpha_sensitivity_split,
             100.0 * report.alpha_sensitivity_split / report.best_mse_split);
    println!("    Unified: σ(MSE) = {:.6} (CoV: {:.2}%)",
             report.alpha_sensitivity_unified,
             100.0 * report.alpha_sensitivity_unified / report.best_mse_unified);

    println!("\n📈 DETAILED METRICS BY ALPHA");
    println!("{}", "-".repeat(80));
    println!("{:>6} │ {:>12} {:>12} │ {:>10} │ {:>12} {:>12} │ {:>8}",
             "Alpha", "MSE Split", "MSE Unified", "Ratio", "Balance S", "Balance U", "Winner");
    println!("{}", "-".repeat(80));

    for m in &report.metrics {
        let winner_str = match m.winner {
            ScalingVariant::Split => "Split",
            ScalingVariant::Unified => "Unified",
        };
        println!("{:>6.3} │ {:>12.6} {:>12.6} │ {:>10.3} │ {:>12.3} {:>12.3} │ {:>8}",
                 m.alpha,
                 m.mse_split,
                 m.mse_unified,
                 m.mse_ratio,
                 m.range_balance_split,
                 m.range_balance_unified,
                 winner_str);
    }

    println!("\n⚡ PERFORMANCE METRICS");
    println!("{}", "-".repeat(80));
    println!("{:>6} │ {:>15} {:>15} │ {:>12}",
             "Alpha", "Split (ns)", "Unified (ns)", "Speedup");
    println!("{}", "-".repeat(80));

    for m in &report.metrics {
        let speedup = m.time_split_ns as f32 / m.time_unified_ns.max(1) as f32;
        println!("{:>6.3} │ {:>15} {:>15} │ {:>12.2}x",
                 m.alpha,
                 m.time_split_ns,
                 m.time_unified_ns,
                 speedup);
    }

    let avg_time_split = report.metrics.iter().map(|m| m.time_split_ns).sum::<u64>() / report.metrics.len() as u64;
    let avg_time_unified = report.metrics.iter().map(|m| m.time_unified_ns).sum::<u64>() / report.metrics.len() as u64;

    println!("{}", "-".repeat(80));
    println!("Average: {:>15} {:>15} │ {:>12.2}x",
             avg_time_split,
             avg_time_unified,
             avg_time_split as f32 / avg_time_unified.max(1) as f32);

    println!("\n🔍 SCALE DISTRIBUTION ANALYSIS");
    println!("{}", "-".repeat(80));
    println!("{:>6} │ {:>10} {:>10} │ {:>10} {:>10} │ {:>12}",
             "Alpha", "Mean S", "Mean U", "Std S", "Std U", "Range Ratio");
    println!("{}", "-".repeat(80));

    for m in &report.metrics {
        println!("{:>6.3} │ {:>10.4} {:>10.4} │ {:>10.4} {:>10.4} │ {:>12.3}",
                 m.alpha,
                 m.scale_mean_split,
                 m.scale_mean_unified,
                 m.scale_std_split,
                 m.scale_std_unified,
                 m.scale_range_ratio);
    }

    println!("\n{}", "=".repeat(80));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compare_scaling_families() {
        let (x, w) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(42));
        let alpha_grid = vec![0.0, 0.5, 1.0];

        let report = compare_scaling_families(&x, &w, &alpha_grid, 8);

        assert_eq!(report.metrics.len(), 3);
        assert!(report.split_wins + report.unified_wins == 3);
        assert!(report.best_mse_split >= 0.0);
        assert!(report.best_mse_unified >= 0.0);
    }

    #[test]
    fn test_compare_distributions() {
        let results = compare_distributions(8, 16, 16, &[0.5], 8, 2);

        assert_eq!(results.len(), 2);
        for r in results {
            assert!(r.split_avg_mse >= 0.0);
            assert!(r.unified_avg_mse >= 0.0);
            assert!(r.advantage_ratio >= 1.0);
        }
    }

    #[test]
    fn test_alpha_sensitivity() {
        let (x, w) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(42));
        let alpha_grid = vec![0.0, 0.25, 0.5, 0.75, 1.0];

        let (split_sens, unified_sens) = analyze_alpha_sensitivity(&x, &w, &alpha_grid, 8);

        assert_eq!(split_sens.alpha_values.len(), 5);
        assert_eq!(unified_sens.alpha_values.len(), 5);
        assert!(split_sens.min_mse <= split_sens.max_mse);
        assert!(unified_sens.min_mse <= unified_sens.max_mse);
    }

    #[test]
    fn test_performance_metrics_positive() {
        let (x, w) = generate_channel_batch(8, 16, 16, GenerationMode::Gaussian, Some(42));
        let report = compare_scaling_families(&x, &w, &[0.5], 8);

        assert!(report.metrics[0].time_split_ns > 0);
        assert!(report.metrics[0].time_unified_ns > 0);
    }
}
