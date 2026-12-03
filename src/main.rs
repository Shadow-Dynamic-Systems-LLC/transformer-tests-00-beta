//! SDS Quantization Example
//!
//! This example demonstrates the evaluation of SQ-Split and SQ-Unified scaling families
//! on synthetic data, comparing their quantization error characteristics.

use sds_quantization::{
    data_generation::{generate_channel_batch, GenerationMode},
    evaluation::{evaluate_scaling_family, ScalingVariant},
};

fn main() {
    println!("SDS Quantization Scaling Law Comparison");
    println!("========================================\n");

    // Configuration
    let batch_size = 16;
    let dim_in = 64;
    let dim_out = 64;
    let bits = 8;
    let n_trials = 10;
    let alpha_grid: Vec<f32> = (0..=8).map(|i| i as f32 / 8.0).collect();

    println!("Configuration:");
    println!("  Batch size: {}", batch_size);
    println!("  Dimensions: {} x {}", dim_in, dim_out);
    println!("  Quantization: {}-bit", bits);
    println!("  Trials: {}", n_trials);
    println!("  Alpha range: {:?}\n", alpha_grid);

    // Run comparison
    let mut mse_split_trials = Vec::new();
    let mut mse_unified_trials = Vec::new();

    for trial in 0..n_trials {
        let (x, w) = generate_channel_batch(
            batch_size,
            dim_in,
            dim_out,
            GenerationMode::GaussianMixed,
            Some(trial as u64),
        );

        let results_split = evaluate_scaling_family(&x, &w, &alpha_grid, bits, ScalingVariant::Split);
        let results_unified = evaluate_scaling_family(&x, &w, &alpha_grid, bits, ScalingVariant::Unified);

        mse_split_trials.push(results_split.mse_error.clone());
        mse_unified_trials.push(results_unified.mse_error.clone());
    }

    // Average MSE across trials
    let n_alphas = alpha_grid.len();
    let mut mse_split_mean = vec![0.0; n_alphas];
    let mut mse_unified_mean = vec![0.0; n_alphas];

    for trial_results in &mse_split_trials {
        for (i, &mse) in trial_results.iter().enumerate() {
            mse_split_mean[i] += mse;
        }
    }
    for trial_results in &mse_unified_trials {
        for (i, &mse) in trial_results.iter().enumerate() {
            mse_unified_mean[i] += mse;
        }
    }

    for mse in &mut mse_split_mean {
        *mse /= n_trials as f32;
    }
    for mse in &mut mse_unified_mean {
        *mse /= n_trials as f32;
    }

    // Display results
    println!("Results (averaged over {} trials):", n_trials);
    println!("-----------------------------------");
    println!("{:>8} {:>15} {:>15}", "Alpha", "SQ-Split MSE", "SQ-Unified MSE");
    println!("{}", "-".repeat(42));

    for i in 0..n_alphas {
        println!(
            "{:>8.3} {:>15.6} {:>15.6}",
            alpha_grid[i], mse_split_mean[i], mse_unified_mean[i]
        );
    }

    // Find best alpha for each method
    let (best_alpha_split, best_mse_split) = alpha_grid
        .iter()
        .zip(mse_split_mean.iter())
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();

    let (best_alpha_unified, best_mse_unified) = alpha_grid
        .iter()
        .zip(mse_unified_mean.iter())
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();

    println!("\nBest configurations:");
    println!("  SQ-Split:   α = {:.3}, MSE = {:.6}", best_alpha_split, best_mse_split);
    println!("  SQ-Unified: α = {:.3}, MSE = {:.6}", best_alpha_unified, best_mse_unified);

    println!("\n✓ Evaluation complete!");
}
