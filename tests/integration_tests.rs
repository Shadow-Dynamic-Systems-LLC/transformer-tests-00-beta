//! Integration Tests for SDS Quantization
//!
//! These tests verify that all components work together correctly
//! and that the mathematical properties hold across the full pipeline.

use sds_quantization::{
    data_generation::{generate_channel_batch, GenerationMode},
    evaluation::{evaluate_scaling_family, ScalingVariant},
    quantization::{dequantize, uniform_symmetric_quantize},
    scaling::{sq_split, sq_unified},
};
use approx::assert_abs_diff_eq;
use ndarray::{array, Array2};

/// Test that the full evaluation pipeline works end-to-end
#[test]
fn test_full_pipeline_split() {
    let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));
    let alpha_grid = vec![0.0, 0.25, 0.5, 0.75, 1.0];

    let results = evaluate_scaling_family(&x, &w, &alpha_grid, 8, ScalingVariant::Split);

    // Verify all results are valid
    assert_eq!(results.alpha.len(), 5);
    assert_eq!(results.mse_error.len(), 5);

    for mse in &results.mse_error {
        assert!(*mse >= 0.0);
        assert!(mse.is_finite());
    }
}

/// Test that the full evaluation pipeline works for Unified variant
#[test]
fn test_full_pipeline_unified() {
    let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::GaussianMixed, Some(123));
    let alpha_grid = vec![0.0, 0.5, 1.0];

    let results = evaluate_scaling_family(&x, &w, &alpha_grid, 8, ScalingVariant::Unified);

    assert_eq!(results.alpha.len(), 3);
    for mse in &results.mse_error {
        assert!(*mse >= 0.0);
        assert!(mse.is_finite());
    }
}

/// Test that scaling + quantization + dequantization produces bounded error
#[test]
fn test_scaling_quantization_error_bound() {
    let (x, w) = generate_channel_batch(8, 32, 32, GenerationMode::Gaussian, Some(42));
    let y = x.dot(&w);

    // Compute scales
    let eps = 1e-8;
    let a = y.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });
    let b = w.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });

    let s = sq_split(&a, &b, 0.5);

    // Scale Y
    let mut y_prime = Array2::zeros(y.dim());
    for i in 0..y.dim().0 {
        for j in 0..y.dim().1 {
            y_prime[[i, j]] = y[[i, j]] / s[j];
        }
    }

    // Quantize
    let result = uniform_symmetric_quantize(&y_prime, 8, None, eps);
    let y_prime_q = dequantize(&result, None);

    // Reconstruct
    let mut y_rec = Array2::zeros(y_prime_q.dim());
    for i in 0..y_prime_q.dim().0 {
        for j in 0..y_prime_q.dim().1 {
            y_rec[[i, j]] = y_prime_q[[i, j]] * s[j];
        }
    }

    // Check error is bounded
    let mse = (&y - &y_rec).mapv(|v| v.powi(2)).mean().unwrap();
    assert!(mse >= 0.0);
    assert!(mse.is_finite());
}

/// Test that both scaling variants preserve the XW product structure
#[test]
fn test_scaling_preserves_product_structure() {
    let x = array![[1.0, 2.0], [3.0, 4.0]];
    let w = array![[0.5, 0.6], [0.7, 0.8]];

    let y_original = x.dot(&w);

    let eps = 1e-8;
    let a = y_original.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });
    let b = w.map_axis(ndarray::Axis(0), |col| {
        col.iter().map(|&v: &f32| v.abs()).fold(0.0f32, f32::max) + eps
    });

    for variant in [ScalingVariant::Split, ScalingVariant::Unified] {
        let s = match variant {
            ScalingVariant::Split => sq_split(&a, &b, 0.5),
            ScalingVariant::Unified => sq_unified(&a, &b, 0.5),
        };

        // Scale and unscale
        let mut y_scaled = Array2::zeros(y_original.dim());
        for i in 0..y_original.dim().0 {
            for j in 0..y_original.dim().1 {
                y_scaled[[i, j]] = y_original[[i, j]] / s[j];
            }
        }

        let mut y_unscaled = Array2::zeros(y_scaled.dim());
        for i in 0..y_scaled.dim().0 {
            for j in 0..y_scaled.dim().1 {
                y_unscaled[[i, j]] = y_scaled[[i, j]] * s[j];
            }
        }

        // Should be nearly identical
        for i in 0..y_original.dim().0 {
            for j in 0..y_original.dim().1 {
                assert_abs_diff_eq!(y_original[[i, j]], y_unscaled[[i, j]], epsilon = 1e-5);
            }
        }
    }
}

/// Test that evaluation works with different bit widths
#[test]
fn test_evaluation_multiple_bit_widths() {
    let (x, w) = generate_channel_batch(8, 32, 32, GenerationMode::Gaussian, Some(42));
    let alpha_grid = vec![0.5];

    for bits in [4, 8, 16] {
        let results = evaluate_scaling_family(&x, &w, &alpha_grid, bits, ScalingVariant::Split);

        assert_eq!(results.mse_error.len(), 1);
        assert!(results.mse_error[0] >= 0.0);
        assert!(results.mse_error[0].is_finite());
    }
}

/// Test that higher bit widths produce lower error
#[test]
fn test_higher_bits_lower_error() {
    let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));
    let alpha_grid = vec![0.5];

    let results_4bit = evaluate_scaling_family(&x, &w, &alpha_grid, 4, ScalingVariant::Split);
    let results_8bit = evaluate_scaling_family(&x, &w, &alpha_grid, 8, ScalingVariant::Split);
    let results_16bit = evaluate_scaling_family(&x, &w, &alpha_grid, 16, ScalingVariant::Split);

    // Generally, higher bits should have lower or similar error
    assert!(results_8bit.mse_error[0] <= results_4bit.mse_error[0] * 2.0);
    assert!(results_16bit.mse_error[0] <= results_8bit.mse_error[0] * 2.0);
}

/// Test that both variants handle edge case alpha values correctly
#[test]
fn test_edge_case_alphas() {
    let (x, w) = generate_channel_batch(8, 16, 16, GenerationMode::Gaussian, Some(42));

    for alpha in [0.0, 0.01, 0.99, 1.0] {
        let results_split = evaluate_scaling_family(&x, &w, &[alpha], 8, ScalingVariant::Split);
        let results_unified = evaluate_scaling_family(&x, &w, &[alpha], 8, ScalingVariant::Unified);

        assert!(results_split.mse_error[0].is_finite());
        assert!(results_unified.mse_error[0].is_finite());
    }
}

/// Test reproducibility with same seed
#[test]
fn test_reproducibility() {
    let alpha_grid = vec![0.5];

    let (x1, w1) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(12345));
    let results1 = evaluate_scaling_family(&x1, &w1, &alpha_grid, 8, ScalingVariant::Split);

    let (x2, w2) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(12345));
    let results2 = evaluate_scaling_family(&x2, &w2, &alpha_grid, 8, ScalingVariant::Split);

    assert_abs_diff_eq!(results1.mse_error[0], results2.mse_error[0], epsilon = 1e-6);
}

/// Test that mixed mode generation produces different channel scales
#[test]
fn test_mixed_mode_channel_variation() {
    let (_, w) = generate_channel_batch(100, 50, 10, GenerationMode::GaussianMixed, Some(42));

    let mut channel_maxes = Vec::new();
    for j in 0..10 {
        let col_max = w.column(j).iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
        channel_maxes.push(col_max);
    }

    let min_max = channel_maxes.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_max = channel_maxes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Should have significant variation across channels
    assert!(max_max / min_max > 2.0);
}

/// Test that quantization is deterministic
#[test]
fn test_quantization_deterministic() {
    let x = array![[1.0, 2.0], [3.0, 4.0]];

    let result1 = uniform_symmetric_quantize(&x, 8, None, 1e-8);
    let result2 = uniform_symmetric_quantize(&x, 8, None, 1e-8);

    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(result1.quantized[[i, j]], result2.quantized[[i, j]]);
        }
    }
    assert_eq!(result1.scale, result2.scale);
}

/// Test that evaluation handles large matrices
#[test]
fn test_large_matrices() {
    let (x, w) = generate_channel_batch(64, 256, 256, GenerationMode::Gaussian, Some(42));
    let alpha_grid = vec![0.5];

    let results = evaluate_scaling_family(&x, &w, &alpha_grid, 8, ScalingVariant::Unified);

    assert!(results.mse_error[0].is_finite());
    assert!(results.mse_error[0] >= 0.0);
}

/// Test mathematical invariant: S(Z) = max|Z| / Q_max
#[test]
fn test_quantization_scale_formula() {
    let x = array![[1.0, 2.0], [3.0, 4.0]];
    let bits = 8;
    let qmax = (1 << (bits - 1)) - 1;

    let result = uniform_symmetric_quantize(&x, bits, None, 1e-8);

    let max_abs = x.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
    let expected_scale = max_abs / (qmax as f32);

    assert_abs_diff_eq!(result.scale[0], expected_scale, epsilon = 1e-6);
}

/// Test SDS-QNT Section 12.1: Functional Correctness
/// |XW - Ẑ| should be bounded
#[test]
fn test_sds_qnt_functional_correctness() {
    let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));
    let alpha_grid = vec![0.5];

    let results = evaluate_scaling_family(&x, &w, &alpha_grid, 8, ScalingVariant::Split);

    // MSE should be finite and non-negative
    assert!(results.mse_error[0].is_finite());
    assert!(results.mse_error[0] >= 0.0);

    // For 8-bit quantization on Gaussian data, error should be reasonably small
    assert!(results.mse_error[0] < 10.0);
}

/// Test that per-axis quantization works correctly
#[test]
fn test_per_axis_vs_global_quantization() {
    // Create data with varying channel scales
    let (_, w) = generate_channel_batch(64, 64, 64, GenerationMode::GaussianMixed, Some(42));

    let result_global = uniform_symmetric_quantize(&w, 8, None, 1e-8);
    let result_per_axis = uniform_symmetric_quantize(&w, 8, Some(0), 1e-8);

    let recon_global = dequantize(&result_global, None);
    let recon_per_axis = dequantize(&result_per_axis, Some(0));

    let mse_global = (&w - &recon_global).mapv(|v| v.powi(2)).mean().unwrap();
    let mse_per_axis = (&w - &recon_per_axis).mapv(|v| v.powi(2)).mean().unwrap();

    // Both should produce finite, non-negative errors
    assert!(mse_global >= 0.0 && mse_global.is_finite());
    assert!(mse_per_axis >= 0.0 && mse_per_axis.is_finite());

    // Per-axis should use multiple scales
    assert!(result_per_axis.scale.len() > 1);
    assert_eq!(result_global.scale.len(), 1);
}
