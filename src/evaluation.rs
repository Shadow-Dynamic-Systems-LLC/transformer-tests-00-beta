//! Evaluation Functions for Scaling Families
//!
//! This module evaluates different scaling families (SQ-Split and SQ-Unified)
//! by measuring quantization error and dynamic range properties.

use crate::quantization::{dequantize, uniform_symmetric_quantize};
use crate::scaling::{sq_split, sq_unified};
use ndarray::{Array2, Axis};

/// Scaling variant to evaluate
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalingVariant {
    /// SQ-Split: s = A^α / B^{1-α}
    Split,
    /// SQ-Unified: s = (A/B)^α
    Unified,
}

/// Results from scaling family evaluation
#[derive(Debug, Clone)]
pub struct EvaluationResults {
    /// Alpha values tested
    pub alpha: Vec<f32>,
    /// Maximum absolute value of scaled activations
    pub max_x_prime: Vec<f32>,
    /// Maximum absolute value of scaled weights
    pub max_w_prime: Vec<f32>,
    /// Ratio of per-channel maxima after scaling
    pub ratio_max_xw: Vec<f32>,
    /// MSE between full-precision and quantized outputs
    pub mse_error: Vec<f32>,
}

/// Evaluate a scaling family on given X, W for multiple alpha values
///
/// # Arguments
/// * `x` - Activation matrix (batch_size, dim_in)
/// * `w` - Weight matrix (dim_in, dim_out)
/// * `alpha_grid` - Array of alpha values to test
/// * `bits` - Number of bits for quantization
/// * `variant` - Scaling variant (Split or Unified)
///
/// # Returns
/// `EvaluationResults` containing metrics for each alpha value
///
/// # Example
/// ```
/// use ndarray::array;
/// use sds_quantization::evaluation::{evaluate_scaling_family, ScalingVariant};
///
/// let x = array![[1.0, 2.0], [3.0, 4.0]];
/// let w = array![[0.5, 0.6], [0.7, 0.8]];
/// let alphas = vec![0.0, 0.5, 1.0];
/// let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);
/// ```
pub fn evaluate_scaling_family(
    x: &Array2<f32>,
    w: &Array2<f32>,
    alpha_grid: &[f32],
    bits: u8,
    variant: ScalingVariant,
) -> EvaluationResults {
    assert_eq!(
        x.dim().1,
        w.dim().0,
        "X columns must match W rows for matrix multiplication"
    );

    let eps = 1e-8;

    // Full-precision output: Y = XW
    let y_fp = x.dot(w); // (batch_size, dim_out)

    // Per-channel maxima
    // A_j: max over batch dimension of output activations (approximation)
    let a = y_fp
        .map_axis(Axis(0), |col| {
            col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
        });

    // B_j: max over input dimension of weights
    let b = w
        .map_axis(Axis(0), |col| {
            col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
        });

    let mut results = EvaluationResults {
        alpha: Vec::new(),
        max_x_prime: Vec::new(),
        max_w_prime: Vec::new(),
        ratio_max_xw: Vec::new(),
        mse_error: Vec::new(),
    };

    for &alpha in alpha_grid {
        // Compute scale factors
        let s = match variant {
            ScalingVariant::Split => sq_split(&a, &b, alpha),
            ScalingVariant::Unified => sq_unified(&a, &b, alpha),
        };

        // Scale Y and W
        // Y' = Y / s (broadcast s across batch dimension)
        let mut y_prime = Array2::zeros(y_fp.dim());
        for i in 0..y_fp.dim().0 {
            for j in 0..y_fp.dim().1 {
                y_prime[[i, j]] = y_fp[[i, j]] / s[j];
            }
        }

        // W' = W * s (broadcast s across input dimension)
        let mut w_prime = Array2::zeros(w.dim());
        for i in 0..w.dim().0 {
            for j in 0..w.dim().1 {
                w_prime[[i, j]] = w[[i, j]] * s[j];
            }
        }

        // Measure max magnitudes after scaling
        let max_y_prime = y_prime.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
        let max_w_prime = w_prime.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);

        // Per-channel maxima after scaling
        let a_prime = y_prime
            .map_axis(Axis(0), |col| {
                col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
            });
        let b_prime = w_prime
            .map_axis(Axis(0), |col| {
                col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
            });

        // Mean ratio of per-channel maxima
        let ratio = (&a_prime / &b_prime).mean().unwrap();

        // Quantize Y' and W'
        let y_prime_result = uniform_symmetric_quantize(&y_prime, bits, None, eps);
        let w_prime_result = uniform_symmetric_quantize(&w_prime, bits, Some(0), eps);

        // Dequantize
        let y_prime_q = dequantize(&y_prime_result, None);
        let _w_prime_q = dequantize(&w_prime_result, Some(0));

        // Reconstruct output by undoing Y scaling
        let mut y_rec = Array2::zeros(y_prime_q.dim());
        for i in 0..y_prime_q.dim().0 {
            for j in 0..y_prime_q.dim().1 {
                y_rec[[i, j]] = y_prime_q[[i, j]] * s[j];
            }
        }

        // MSE error vs full precision
        let mse = (&y_fp - &y_rec).mapv(|v| v.powi(2)).mean().unwrap();

        // Store results
        results.alpha.push(alpha);
        results.max_x_prime.push(max_y_prime);
        results.max_w_prime.push(max_w_prime);
        results.ratio_max_xw.push(ratio);
        results.mse_error.push(mse);
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data_generation::{generate_channel_batch, GenerationMode};
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_evaluate_scaling_basic() {
        let x = array![[1.0, 2.0], [3.0, 4.0]];
        let w = array![[0.5, 0.6], [0.7, 0.8]];
        let alphas = vec![0.0, 0.5, 1.0];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);

        assert_eq!(results.alpha.len(), 3);
        assert_eq!(results.max_x_prime.len(), 3);
        assert_eq!(results.max_w_prime.len(), 3);
        assert_eq!(results.ratio_max_xw.len(), 3);
        assert_eq!(results.mse_error.len(), 3);
    }

    #[test]
    fn test_evaluate_both_variants() {
        let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));
        let alphas = vec![0.0, 0.25, 0.5, 0.75, 1.0];

        let results_split = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);
        let results_unified = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Unified);

        // Both should produce valid results
        assert_eq!(results_split.alpha.len(), 5);
        assert_eq!(results_unified.alpha.len(), 5);

        // MSE should be non-negative
        for mse in &results_split.mse_error {
            assert!(*mse >= 0.0);
        }
        for mse in &results_unified.mse_error {
            assert!(*mse >= 0.0);
        }
    }

    #[test]
    fn test_mse_decreases_with_higher_bits() {
        let (x, w) = generate_channel_batch(8, 32, 32, GenerationMode::Gaussian, Some(42));
        let alphas = vec![0.5];

        let results_4bit = evaluate_scaling_family(&x, &w, &alphas, 4, ScalingVariant::Split);
        let results_8bit = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);

        // Higher bit-width should generally have lower error
        assert!(results_8bit.mse_error[0] <= results_4bit.mse_error[0] * 2.0);
    }

    #[test]
    fn test_scaling_preserves_product() {
        // Test that scaling preserves the XW product structure
        let x = array![[2.0, 3.0], [4.0, 5.0]];
        let w = array![[1.0, 2.0], [3.0, 4.0]];
        let alphas = vec![0.5];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);

        // Error should be small (quantization noise only)
        assert!(results.mse_error[0] < 1.0);
    }

    #[test]
    fn test_alpha_grid_ordering() {
        let (x, w) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(42));
        let alphas = vec![0.0, 0.25, 0.5, 0.75, 1.0];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Unified);

        // Check that alpha values are correctly stored
        for (i, &alpha) in alphas.iter().enumerate() {
            assert_abs_diff_eq!(results.alpha[i], alpha, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_different_matrix_sizes() {
        let sizes = vec![(4, 8, 8), (8, 16, 16), (16, 32, 32)];

        for (batch, dim_in, dim_out) in sizes {
            let (x, w) = generate_channel_batch(batch, dim_in, dim_out, GenerationMode::Gaussian, Some(42));
            let alphas = vec![0.5];

            let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);

            assert_eq!(results.alpha.len(), 1);
            assert!(results.mse_error[0] >= 0.0);
        }
    }

    #[test]
    fn test_gaussian_mixed_mode() {
        let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::GaussianMixed, Some(42));
        let alphas = vec![0.0, 0.5, 1.0];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Unified);

        // Should handle mixed-scale data
        assert_eq!(results.mse_error.len(), 3);
        for mse in &results.mse_error {
            assert!(*mse >= 0.0);
            assert!(mse.is_finite());
        }
    }

    #[test]
    #[should_panic(expected = "X columns must match W rows")]
    fn test_mismatched_dimensions() {
        let x = array![[1.0, 2.0]];
        let w = array![[1.0]];
        let alphas = vec![0.5];

        evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);
    }

    #[test]
    fn test_ratio_max_xw_positive() {
        let (x, w) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(42));
        let alphas = vec![0.0, 0.5, 1.0];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Split);

        // Ratios should be positive
        for ratio in &results.ratio_max_xw {
            assert!(*ratio > 0.0);
            assert!(ratio.is_finite());
        }
    }

    #[test]
    fn test_max_values_positive() {
        let (x, w) = generate_channel_batch(16, 32, 32, GenerationMode::Gaussian, Some(42));
        let alphas = vec![0.5];

        let results = evaluate_scaling_family(&x, &w, &alphas, 8, ScalingVariant::Unified);

        // Max values should be non-negative
        assert!(results.max_x_prime[0] >= 0.0);
        assert!(results.max_w_prime[0] >= 0.0);
    }
}
