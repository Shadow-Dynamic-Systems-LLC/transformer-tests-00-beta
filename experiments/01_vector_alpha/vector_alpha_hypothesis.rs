//! Vector Alpha Hypothesis Testing
//!
//! This experiment tests the hypothesis that alpha should be a per-channel vector
//! rather than a global scalar, potentially unlocking a richer optimization landscape.
//!
//! We compare:
//! 1. Scalar alpha: Single α applied to all channels
//! 2. Vector alpha: Per-channel α_j for each channel j
//! 3. Optimized vector alpha: Best α_j found through optimization

use ndarray::{Array1, Array2};
use sds_quantization::{
    data_generation::{generate_channel_batch, GenerationMode},
    quantization::uniform_symmetric_quantize,
};

/// Vectorized SQ-Split: s_j(α_j) = A_j^{α_j} / B_j^{1-α_j}
fn sq_split_vector(a: &Array1<f32>, b: &Array1<f32>, alpha_vec: &Array1<f32>) -> Array1<f32> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), alpha_vec.len());

    a.iter()
        .zip(b.iter())
        .zip(alpha_vec.iter())
        .map(|((&aj, &bj), &alpha_j)| {
            aj.powf(alpha_j) / bj.powf(1.0 - alpha_j)
        })
        .collect()
}

/// Vectorized SQ-Unified: s_j(α_j) = (A_j / B_j)^{α_j}
fn sq_unified_vector(a: &Array1<f32>, b: &Array1<f32>, alpha_vec: &Array1<f32>) -> Array1<f32> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), alpha_vec.len());

    a.iter()
        .zip(b.iter())
        .zip(alpha_vec.iter())
        .map(|((&aj, &bj), &alpha_j)| {
            (aj / bj).powf(alpha_j)
        })
        .collect()
}

/// Calculate MSE for quantization with given scaling
fn calculate_mse(x: &Array2<f32>, w: &Array2<f32>, scales: &Array1<f32>) -> f32 {
    let x_scaled = x / scales;
    let w_scaled = w * scales;

    let x_q_result = uniform_symmetric_quantize(&x_scaled, 8, None, 1e-8);
    let w_q_result = uniform_symmetric_quantize(&w_scaled, 8, None, 1e-8);

    // Dequantize back to float
    let x_q_float = x_q_result.quantized.mapv(|v| v as f32) * x_q_result.scale[0];
    let w_q_float = w_q_result.quantized.mapv(|v| v as f32) * w_q_result.scale[0];

    let original = x.dot(w);
    let quantized = x_q_float.dot(&w_q_float);

    let diff = &original - &quantized;
    (diff.mapv(|x| x * x).sum() / diff.len() as f32).sqrt()
}

/// Optimize alpha vector using simple grid search per channel
fn optimize_alpha_vector(
    x: &Array2<f32>,
    w: &Array2<f32>,
    method: &str,
    granularity: usize,
) -> (Array1<f32>, f32) {
    let n_channels = x.ncols();
    let mut best_alpha_vec = Array1::from_elem(n_channels, 0.5);
    let mut best_mse = f32::INFINITY;

    // Grid search: try different alpha values for each channel independently
    let alpha_candidates: Vec<f32> = (0..=granularity)
        .map(|i| i as f32 / granularity as f32)
        .collect();

    // Per-channel maxima
    let a: Array1<f32> = x.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });
    let b: Array1<f32> = w.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });

    // Optimize each channel independently (greedy approach)
    for channel in 0..n_channels {
        let mut best_channel_alpha = 0.5;
        let mut best_channel_mse = f32::INFINITY;

        for &alpha in &alpha_candidates {
            let mut test_alpha_vec = best_alpha_vec.clone();
            test_alpha_vec[channel] = alpha;

            let scales = if method == "split" {
                sq_split_vector(&a, &b, &test_alpha_vec)
            } else {
                sq_unified_vector(&a, &b, &test_alpha_vec)
            };

            let mse = calculate_mse(x, w, &scales);

            if mse < best_channel_mse {
                best_channel_mse = mse;
                best_channel_alpha = alpha;
            }
        }

        best_alpha_vec[channel] = best_channel_alpha;
        best_mse = best_channel_mse;
    }

    (best_alpha_vec, best_mse)
}

use std::fs::File;
use std::io::Write;

fn main() {
    println!("=== Vector Alpha Hypothesis Testing ===\n");

    // Generate test data with mixed characteristics
    // X: (batch_size, channels), W: (channels, channels) for matrix multiplication
    let channels = 64;
    let batch_size = 100;
    let (x, w) = generate_channel_batch(batch_size, channels, channels, GenerationMode::GaussianMixed, Some(42));

    // Calculate per-channel statistics
    // For X (batch_size, channels): max over batch dimension
    // For W (channels, channels): max over rows (input dimension)
    let a: Array1<f32> = x.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });
    let b: Array1<f32> = w.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });

    println!("Data shape: X = {}×{}, W = {}×{}", x.nrows(), x.ncols(), w.nrows(), w.ncols());
    println!("Number of channels: {}", a.len());
    println!("A (activation max) range: [{:.2}, {:.2}]",
             a.iter().cloned().fold(f32::INFINITY, f32::min),
             a.iter().cloned().fold(0.0, f32::max));
    println!("B (weight max) range: [{:.2}, {:.2}]\n",
             b.iter().cloned().fold(f32::INFINITY, f32::min),
             b.iter().cloned().fold(0.0, f32::max));

    // Test both methods
    for method in &["split", "unified"] {
        println!("--- {} Method ---", method.to_uppercase());

        // 1. Best scalar alpha (baseline from existing experiments)
        let scalar_alpha = if *method == "split" { 1.0 } else { 0.5 };
        let scalar_alpha_vec = Array1::from_elem(a.len(), scalar_alpha);

        let scalar_scales = if *method == "split" {
            sq_split_vector(&a, &b, &scalar_alpha_vec)
        } else {
            sq_unified_vector(&a, &b, &scalar_alpha_vec)
        };
        let scalar_mse = calculate_mse(&x, &w, &scalar_scales);

        println!("Scalar α = {:.2}: MSE = {:.6}", scalar_alpha, scalar_mse);

        // 2. Random vector alpha (sanity check)
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let random_alpha_vec: Array1<f32> = Array1::from_shape_fn(a.len(), |_| rng.gen_range(0.0..1.0));

        let random_scales = if *method == "split" {
            sq_split_vector(&a, &b, &random_alpha_vec)
        } else {
            sq_unified_vector(&a, &b, &random_alpha_vec)
        };
        let random_mse = calculate_mse(&x, &w, &random_scales);

        println!("Random α vector: MSE = {:.6}", random_mse);

        // 3. Optimized vector alpha
        println!("Optimizing α vector (this may take a moment)...");
        let (opt_alpha_vec, opt_mse) = optimize_alpha_vector(&x, &w, method, 10);

        println!("Optimized α vector: MSE = {:.6}", opt_mse);

        // Analysis
        let improvement = ((scalar_mse - opt_mse) / scalar_mse) * 100.0;
        println!("\n  Improvement over scalar: {:.2}%", improvement);
        println!("  α vector stats:");
        println!("    Mean: {:.3}", opt_alpha_vec.mean().unwrap());
        println!("    Std:  {:.3}", opt_alpha_vec.std(0.0));
        println!("    Min:  {:.3}", opt_alpha_vec.iter().cloned().fold(f32::INFINITY, f32::min));
        println!("    Max:  {:.3}", opt_alpha_vec.iter().cloned().fold(0.0, f32::max));

        // Show alpha distribution per channel type
        let ratio_ab = &a / &b;
        let mut alpha_by_ratio: Vec<(f32, f32)> = ratio_ab.iter()
            .zip(opt_alpha_vec.iter())
            .map(|(&r, &a)| (r, a))
            .collect();
        alpha_by_ratio.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        println!("\n  α vs A/B ratio correlation:");
        println!("    Channels with low A/B ratio  (< 1): α = {:.3} ± {:.3}",
                 opt_alpha_vec.iter()
                     .zip(ratio_ab.iter())
                     .filter(|(_, &r)| r < 1.0)
                     .map(|(a, _)| a)
                     .sum::<f32>() / opt_alpha_vec.iter().zip(ratio_ab.iter()).filter(|(_, &r)| r < 1.0).count() as f32,
                 0.0);
        println!("    Channels with high A/B ratio (> 1): α = {:.3} ± {:.3}",
                 opt_alpha_vec.iter()
                     .zip(ratio_ab.iter())
                     .filter(|(_, &r)| r > 1.0)
                     .map(|(a, _)| a)
                     .sum::<f32>() / opt_alpha_vec.iter().zip(ratio_ab.iter()).filter(|(_, &r)| r > 1.0).count() as f32,
                 0.0);

        println!("\n");
    }

    println!("\n=== CONCLUSION ===");
    println!("If vector α shows significant improvement, the hypothesis is confirmed:");
    println!("Alpha should be a per-channel parameter, not a global scalar!");

    // Export detailed per-channel analysis for unified (since it showed improvement)
    println!("\nExporting per-channel analysis to vector_alpha_analysis.csv...");

    // Re-optimize unified to get the alpha vector
    let (opt_alpha_unified, _) = optimize_alpha_vector(&x, &w, "unified", 10);

    let ratio_ab = &a / &b;
    let mut file = File::create("vector_alpha_analysis.csv").unwrap();
    writeln!(file, "channel,A_max,B_max,AB_ratio,optimal_alpha_unified,log_AB_ratio").unwrap();

    for i in 0..a.len() {
        writeln!(
            file,
            "{},{},{},{},{},{}",
            i,
            a[i],
            b[i],
            ratio_ab[i],
            opt_alpha_unified[i],
            ratio_ab[i].ln()
        ).unwrap();
    }

    println!("Exported {} channels to vector_alpha_analysis.csv", a.len());
}
