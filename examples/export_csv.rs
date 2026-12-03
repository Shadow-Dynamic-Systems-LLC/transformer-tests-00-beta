//! Export Comparison Data to CSV for Analysis
//!
//! This example exports detailed comparison metrics to CSV files
//! for further analysis in Excel, Python, R, etc.
//!
//! Run with: cargo run --example export_csv --release

use sds_quantization::{
    compare_scaling_families, compare_distributions, analyze_alpha_sensitivity,
    generate_channel_batch, GenerationMode,
};
use std::fs::File;
use std::io::Write;

fn main() -> std::io::Result<()> {
    println!("Exporting comparison data to CSV files...\n");

    let batch_size = 32;
    let dim_in = 128;
    let dim_out = 128;
    let bits = 8;
    let alpha_grid: Vec<f32> = (0..=20).map(|i| i as f32 / 20.0).collect();

    // ========================================================================
    // Export 1: Detailed metrics per alpha
    // ========================================================================
    println!("📊 Generating detailed_metrics.csv...");

    let (x, w) = generate_channel_batch(batch_size, dim_in, dim_out, GenerationMode::GaussianMixed, Some(42));
    let report = compare_scaling_families(&x, &w, &alpha_grid, bits);

    let mut file = File::create("detailed_metrics.csv")?;
    writeln!(file, "alpha,mse_split,mse_unified,mse_ratio,winner,max_x_split,max_x_unified,max_w_split,max_w_unified,range_balance_split,range_balance_unified,scale_mean_split,scale_std_split,scale_mean_unified,scale_std_unified,scale_range_ratio,time_split_ns,time_unified_ns,speedup")?;

    for m in &report.metrics {
        let winner = match m.winner {
            sds_quantization::evaluation::ScalingVariant::Split => "Split",
            sds_quantization::evaluation::ScalingVariant::Unified => "Unified",
        };
        let speedup = m.time_split_ns as f32 / m.time_unified_ns.max(1) as f32;

        writeln!(file, "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                 m.alpha,
                 m.mse_split,
                 m.mse_unified,
                 m.mse_ratio,
                 winner,
                 m.max_x_split,
                 m.max_x_unified,
                 m.max_w_split,
                 m.max_w_unified,
                 m.range_balance_split,
                 m.range_balance_unified,
                 m.scale_mean_split,
                 m.scale_std_split,
                 m.scale_mean_unified,
                 m.scale_std_unified,
                 m.scale_range_ratio,
                 m.time_split_ns,
                 m.time_unified_ns,
                 speedup)?;
    }

    println!("   ✓ Written {} rows", report.metrics.len());

    // ========================================================================
    // Export 2: Alpha sensitivity analysis
    // ========================================================================
    println!("📊 Generating alpha_sensitivity.csv...");

    let (split_sens, unified_sens) = analyze_alpha_sensitivity(&x, &w, &alpha_grid, bits);

    let mut file = File::create("alpha_sensitivity.csv")?;
    writeln!(file, "alpha,mse_split,mse_unified")?;

    for i in 0..split_sens.alpha_values.len() {
        writeln!(file, "{},{},{}",
                 split_sens.alpha_values[i],
                 split_sens.mse_values[i],
                 unified_sens.mse_values[i])?;
    }

    println!("   ✓ Written {} rows", split_sens.alpha_values.len());

    // ========================================================================
    // Export 3: Distribution comparison
    // ========================================================================
    println!("📊 Generating distribution_comparison.csv...");

    let dist_results = compare_distributions(batch_size, dim_in, dim_out, &alpha_grid, bits, 20);

    let mut file = File::create("distribution_comparison.csv")?;
    writeln!(file, "distribution,split_avg_mse,unified_avg_mse,split_best_alpha,unified_best_alpha,winner,advantage_ratio")?;

    for result in &dist_results {
        let winner = match result.winner {
            sds_quantization::evaluation::ScalingVariant::Split => "Split",
            sds_quantization::evaluation::ScalingVariant::Unified => "Unified",
        };
        writeln!(file, "{},{},{},{},{},{},{}",
                 result.distribution,
                 result.split_avg_mse,
                 result.unified_avg_mse,
                 result.split_best_alpha,
                 result.unified_best_alpha,
                 winner,
                 result.advantage_ratio)?;
    }

    println!("   ✓ Written {} rows", dist_results.len());

    // ========================================================================
    // Export 4: Summary statistics
    // ========================================================================
    println!("📊 Generating summary_statistics.csv...");

    let mut file = File::create("summary_statistics.csv")?;
    writeln!(file, "metric,value")?;
    writeln!(file, "best_alpha_split,{}", report.best_alpha_split)?;
    writeln!(file, "best_alpha_unified,{}", report.best_alpha_unified)?;
    writeln!(file, "best_mse_split,{}", report.best_mse_split)?;
    writeln!(file, "best_mse_unified,{}", report.best_mse_unified)?;
    writeln!(file, "alpha_sensitivity_split,{}", report.alpha_sensitivity_split)?;
    writeln!(file, "alpha_sensitivity_unified,{}", report.alpha_sensitivity_unified)?;
    writeln!(file, "split_wins,{}", report.split_wins)?;
    writeln!(file, "unified_wins,{}", report.unified_wins)?;
    writeln!(file, "split_cov,{}", split_sens.coefficient_of_variation)?;
    writeln!(file, "unified_cov,{}", unified_sens.coefficient_of_variation)?;
    writeln!(file, "split_mse_range,{}", split_sens.mse_range)?;
    writeln!(file, "unified_mse_range,{}", unified_sens.mse_range)?;

    let avg_speedup = report.metrics.iter()
        .map(|m| m.time_split_ns as f32 / m.time_unified_ns.max(1) as f32)
        .sum::<f32>() / report.metrics.len() as f32;
    writeln!(file, "avg_speedup_split_vs_unified,{}", avg_speedup)?;

    println!("   ✓ Written summary statistics");

    println!("\n✅ All CSV files generated successfully!");
    println!("\nFiles created:");
    println!("  • detailed_metrics.csv        - Per-alpha comparison metrics");
    println!("  • alpha_sensitivity.csv       - MSE vs alpha curves");
    println!("  • distribution_comparison.csv - Performance across distributions");
    println!("  • summary_statistics.csv      - Aggregate statistics");

    println!("\n📈 Visualization suggestions:");
    println!("  • Plot alpha_sensitivity.csv to see MSE curves");
    println!("  • Create scatter plots from detailed_metrics.csv");
    println!("  • Compare distributions with bar charts");

    Ok(())
}
