//! Comprehensive Comparison of SQ-Split vs SQ-Unified
//!
//! This example performs deep analysis comparing the two scaling families across:
//! - Multiple alpha values
//! - Different data distributions
//! - Quality metrics (MSE, dynamic range)
//! - Performance characteristics (computation time)
//! - Alpha sensitivity
//!
//! Run with: cargo run --example compare --release

use sds_quantization::{
    compare_distributions, compare_scaling_families, analyze_alpha_sensitivity,
    print_comparison_report, generate_channel_batch, GenerationMode,
};

fn main() {
    println!("\n{}", "█".repeat(80));
    println!("  SQ-SPLIT vs SQ-UNIFIED: Deep Comparative Analysis");
    println!("{}\n", "█".repeat(80));

    // Configuration
    let batch_size = 32;
    let dim_in = 128;
    let dim_out = 128;
    let bits = 8;
    let alpha_grid: Vec<f32> = (0..=16).map(|i| i as f32 / 16.0).collect();

    println!("⚙️  Configuration:");
    println!("   Batch size:    {}", batch_size);
    println!("   Dimensions:    {} × {}", dim_in, dim_out);
    println!("   Quantization:  {}-bit", bits);
    println!("   Alpha samples: {}", alpha_grid.len());

    // ========================================================================
    // Part 1: Detailed Single-Distribution Comparison
    // ========================================================================
    println!("\n\n");
    println!("{}", "━".repeat(80));
    println!("PART 1: DETAILED ANALYSIS ON MIXED GAUSSIAN DATA");
    println!("{}", "━".repeat(80));

    let (x, w) = generate_channel_batch(batch_size, dim_in, dim_out, GenerationMode::GaussianMixed, Some(42));
    let report = compare_scaling_families(&x, &w, &alpha_grid, bits);

    print_comparison_report(&report);

    // ========================================================================
    // Part 2: Alpha Sensitivity Analysis
    // ========================================================================
    println!("\n\n");
    println!("{}", "━".repeat(80));
    println!("PART 2: ALPHA SENSITIVITY ANALYSIS");
    println!("{}", "━".repeat(80));

    let (split_sens, unified_sens) = analyze_alpha_sensitivity(&x, &w, &alpha_grid, bits);

    println!("\n🎯 SQ-SPLIT Sensitivity:");
    println!("   Optimal α:     {:.3}", split_sens.optimal_alpha);
    println!("   Min MSE:       {:.6}", split_sens.min_mse);
    println!("   Max MSE:       {:.6}", split_sens.max_mse);
    println!("   MSE Range:     {:.6} ({:.1}% of min)",
             split_sens.mse_range,
             100.0 * split_sens.mse_range / split_sens.min_mse);
    println!("   CoV:           {:.2}% (lower = more robust to α choice)",
             100.0 * split_sens.coefficient_of_variation);

    println!("\n🎯 SQ-UNIFIED Sensitivity:");
    println!("   Optimal α:     {:.3}", unified_sens.optimal_alpha);
    println!("   Min MSE:       {:.6}", unified_sens.min_mse);
    println!("   Max MSE:       {:.6}", unified_sens.max_mse);
    println!("   MSE Range:     {:.6} ({:.1}% of min)",
             unified_sens.mse_range,
             100.0 * unified_sens.mse_range / unified_sens.min_mse);
    println!("   CoV:           {:.2}% (lower = more robust to α choice)",
             100.0 * unified_sens.coefficient_of_variation);

    // Comparative robustness
    let split_robustness_score = 1.0 / split_sens.coefficient_of_variation;
    let unified_robustness_score = 1.0 / unified_sens.coefficient_of_variation;

    println!("\n📊 Robustness Comparison:");
    if split_robustness_score > unified_robustness_score {
        println!("   ✓ SQ-Split is {:.2}x more robust to alpha choice",
                 split_robustness_score / unified_robustness_score);
        println!("     (Less sensitive to suboptimal α selection)");
    } else {
        println!("   ✓ SQ-Unified is {:.2}x more robust to alpha choice",
                 unified_robustness_score / split_robustness_score);
        println!("     (Less sensitive to suboptimal α selection)");
    }

    // ========================================================================
    // Part 3: Cross-Distribution Comparison
    // ========================================================================
    println!("\n\n");
    println!("{}", "━".repeat(80));
    println!("PART 3: CROSS-DISTRIBUTION ANALYSIS");
    println!("{}", "━".repeat(80));

    println!("\n⏳ Running {} trials per distribution...", 10);
    let dist_results = compare_distributions(batch_size, dim_in, dim_out, &alpha_grid, bits, 10);

    println!("\n📊 Distribution-Specific Performance:");
    println!("{}", "-".repeat(80));
    println!("{:25} │ {:>12} {:>12} │ {:>12} {:>12} │ {:>8} {:>10}",
             "Distribution", "MSE Split", "MSE Unified", "Best α S", "Best α U", "Winner", "Advantage");
    println!("{}", "-".repeat(80));

    for result in &dist_results {
        let winner_str = match result.winner {
            sds_quantization::evaluation::ScalingVariant::Split => "Split",
            sds_quantization::evaluation::ScalingVariant::Unified => "Unified",
        };
        println!("{:25} │ {:>12.6} {:>12.6} │ {:>12.3} {:>12.3} │ {:>8} {:>10.2}x",
                 result.distribution,
                 result.split_avg_mse,
                 result.unified_avg_mse,
                 result.split_best_alpha,
                 result.unified_best_alpha,
                 winner_str,
                 result.advantage_ratio);
    }

    // ========================================================================
    // Part 4: Key Insights Summary
    // ========================================================================
    println!("\n\n");
    println!("{}", "━".repeat(80));
    println!("PART 4: KEY INSIGHTS & RECOMMENDATIONS");
    println!("{}", "━".repeat(80));

    println!("\n💡 FUNCTIONAL DIFFERENCES:");
    println!("\n   SQ-Split: s = A^α / B^(1-α)");
    println!("   • Asymmetric scaling law");
    println!("   • Depends on absolute magnitudes of A and B");
    println!("   • At α=0: transfers all scale to weights (s=1/B)");
    println!("   • At α=1: transfers all scale to activations (s=A)");
    println!("   • Best for: Balanced absolute magnitudes");

    println!("\n   SQ-Unified: s = (A/B)^α");
    println!("   • Symmetric in log-space");
    println!("   • Depends only on ratio A/B");
    println!("   • At α=0: no scaling (s=1)");
    println!("   • At α=1: pure ratio scaling (s=A/B)");
    println!("   • Best for: Handling magnitude disparities");

    println!("\n💡 PERFORMANCE CHARACTERISTICS:");
    let avg_speedup = report.metrics.iter()
        .map(|m| m.time_split_ns as f32 / m.time_unified_ns.max(1) as f32)
        .sum::<f32>() / report.metrics.len() as f32;

    if avg_speedup > 1.0 {
        println!("\n   ✓ SQ-Unified is {:.2}x faster on average", avg_speedup);
        println!("     Reason: Single division (A/B) then power, vs two separate powers");
    } else {
        println!("\n   ✓ SQ-Split is {:.2}x faster on average", 1.0 / avg_speedup);
    }

    println!("\n💡 QUALITY CHARACTERISTICS:");
    if report.best_mse_split < report.best_mse_unified {
        println!("\n   ✓ SQ-Split achieves {:.2}x lower MSE at optimal α",
                 report.best_mse_unified / report.best_mse_split);
        println!("     Best α: {:.3}", report.best_alpha_split);
    } else {
        println!("\n   ✓ SQ-Unified achieves {:.2}x lower MSE at optimal α",
                 report.best_mse_split / report.best_mse_unified);
        println!("     Best α: {:.3}", report.best_alpha_unified);
    }

    println!("\n💡 PRACTICAL RECOMMENDATIONS:");
    println!("\n   1. For Production Deployment:");
    if split_sens.coefficient_of_variation < unified_sens.coefficient_of_variation {
        println!("      → Use SQ-Split (more robust to α miscalibration)");
        println!("        Safe α range: [{:.2}, {:.2}]",
                 report.best_alpha_split - 0.1,
                 report.best_alpha_split + 0.1);
    } else {
        println!("      → Use SQ-Unified (more robust to α miscalibration)");
        println!("        Safe α range: [{:.2}, {:.2}]",
                 report.best_alpha_unified - 0.1,
                 report.best_alpha_unified + 0.1);
    }

    println!("\n   2. For Maximum Quality:");
    if report.best_mse_split < report.best_mse_unified {
        println!("      → Use SQ-Split with α = {:.3}", report.best_alpha_split);
    } else {
        println!("      → Use SQ-Unified with α = {:.3}", report.best_alpha_unified);
    }

    println!("\n   3. For Mixed Data Distributions:");
    let mixed_result = dist_results.iter().find(|r| r.distribution.contains("Mixed")).unwrap();
    match mixed_result.winner {
        sds_quantization::evaluation::ScalingVariant::Split => {
            println!("      → SQ-Split performs {:.2}x better", mixed_result.advantage_ratio);
        }
        sds_quantization::evaluation::ScalingVariant::Unified => {
            println!("      → SQ-Unified performs {:.2}x better", mixed_result.advantage_ratio);
        }
    }

    println!("\n   4. Computational Efficiency:");
    if avg_speedup > 1.05 {
        println!("      → SQ-Unified is preferred ({:.2}x faster)", avg_speedup);
    } else if avg_speedup < 0.95 {
        println!("      → SQ-Split is preferred ({:.2}x faster)", 1.0 / avg_speedup);
    } else {
        println!("      → Both methods have similar performance");
    }

    println!("\n{}", "━".repeat(80));
    println!("✅ Analysis complete!\n");
}
