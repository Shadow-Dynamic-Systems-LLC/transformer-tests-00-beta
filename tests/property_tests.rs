//! Property-Based Tests for Mathematical Invariants
//!
//! These tests use proptest to verify that mathematical properties hold
//! across a wide range of inputs.

use sds_quantization::{
    quantization::{dequantize, uniform_symmetric_quantize},
    scaling::{sq_split, sq_unified},
};
use approx::assert_abs_diff_eq;
use ndarray::{array, Array1, Array2};
use proptest::prelude::*;

/// Generate valid alpha values in [0, 1]
fn alpha_strategy() -> impl Strategy<Value = f32> {
    0.0..=1.0_f32
}

/// Generate pair of positive channel maxima with same length
fn channel_maxima_pair_strategy() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
    (1usize..10).prop_flat_map(|len| {
        (
            prop::collection::vec(0.1..100.0_f32, len..=len),
            prop::collection::vec(0.1..100.0_f32, len..=len),
        )
    })
}

proptest! {
    /// Property: SQ-Split at α=0 should give s = 1/B
    #[test]
    fn prop_sq_split_alpha_zero((a, b) in channel_maxima_pair_strategy()) {
        let a_arr = Array1::from_vec(a);
        let b_arr = Array1::from_vec(b.clone());

        let s = sq_split(&a_arr, &b_arr, 0.0);

        for i in 0..s.len() {
            let expected = 1.0 / b[i];
            assert!((s[i] - expected).abs() < 1e-5);
        }
    }

    /// Property: SQ-Split at α=1 should give s = A
    #[test]
    fn prop_sq_split_alpha_one((a, b) in channel_maxima_pair_strategy()) {
        let a_arr = Array1::from_vec(a.clone());
        let b_arr = Array1::from_vec(b);

        let s = sq_split(&a_arr, &b_arr, 1.0);

        for i in 0..s.len() {
            assert!((s[i] - a[i]).abs() < 1e-5);
        }
    }

    /// Property: SQ-Unified at α=0 should give s = 1
    #[test]
    fn prop_sq_unified_alpha_zero((a, b) in channel_maxima_pair_strategy()) {
        let a_arr = Array1::from_vec(a);
        let b_arr = Array1::from_vec(b);

        let s = sq_unified(&a_arr, &b_arr, 0.0);

        for i in 0..s.len() {
            assert!((s[i] - 1.0).abs() < 1e-5);
        }
    }

    /// Property: SQ-Unified at α=1 should give s = A/B
    #[test]
    fn prop_sq_unified_alpha_one((a, b) in channel_maxima_pair_strategy()) {
        let a_arr = Array1::from_vec(a.clone());
        let b_arr = Array1::from_vec(b.clone());

        let s = sq_unified(&a_arr, &b_arr, 1.0);

        for i in 0..s.len() {
            let expected = a[i] / b[i];
            assert!((s[i] - expected).abs() < 1e-4);
        }
    }

    /// Property: Scaling should preserve XW product
    #[test]
    fn prop_scaling_preserves_product(
        (a, b) in channel_maxima_pair_strategy(),
        alpha in alpha_strategy()
    ) {
        let a_arr = Array1::from_vec(a.clone());
        let b_arr = Array1::from_vec(b.clone());

        for variant in [true, false] {
            let s = if variant {
                sq_split(&a_arr, &b_arr, alpha)
            } else {
                sq_unified(&a_arr, &b_arr, alpha)
            };

            // Check invariant: (A/s) * (B*s) = A*B
            for i in 0..s.len() {
                let x_scaled = a[i] / s[i];
                let w_scaled = b[i] * s[i];
                let product = x_scaled * w_scaled;
                let original = a[i] * b[i];

                assert!((product - original).abs() < 1e-4 * original.abs().max(1.0));
            }
        }
    }

    /// Property: Quantization should be bounded by Q_max
    #[test]
    fn prop_quantization_bounded(
        vals in prop::collection::vec(-1000.0..1000.0_f32, 4..=16).prop_filter("even length", |v| v.len() % 2 == 0),
        bits in 4u8..=16u8
    ) {
        let qmax = (1 << (bits - 1)) - 1;
        let x = Array2::from_shape_vec((2, vals.len() / 2), vals).unwrap();

        let result = uniform_symmetric_quantize(&x, bits, None, 1e-8);

        for &val in result.quantized.iter() {
            assert!(val >= -qmax && val <= qmax);
        }
    }

    /// Property: Quantization error should be bounded by scale/2
    #[test]
    fn prop_quantization_error_bounded(
        vals in prop::collection::vec(-100.0..100.0_f32, 4..=16).prop_filter("even length", |v| v.len() % 2 == 0)
    ) {
        let x = Array2::from_shape_vec((2, vals.len() / 2), vals).unwrap();

        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
        let reconstructed = dequantize(&result, None);

        for i in 0..x.dim().0 {
            for j in 0..x.dim().1 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                // Due to rounding, error should be at most scale/2
                assert!(error <= result.scale[0] / 2.0 + 1e-5);
            }
        }
    }

    /// Property: Dequantization should invert quantization approximately
    #[test]
    fn prop_dequantization_inverts_quantization(
        vals in prop::collection::vec(-50.0..50.0_f32, 4..=16).prop_filter("even length", |v| v.len() % 2 == 0)
    ) {
        let x = Array2::from_shape_vec((2, vals.len() / 2), vals).unwrap();

        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
        let reconstructed = dequantize(&result, None);

        // Should be close to original
        for i in 0..x.dim().0 {
            for j in 0..x.dim().1 {
                let diff = (x[[i, j]] - reconstructed[[i, j]]).abs();
                let relative_error = if x[[i, j]].abs() > 1e-6 {
                    diff / x[[i, j]].abs()
                } else {
                    diff
                };
                // Allow some quantization error
                assert!(relative_error < 0.1 || diff < result.scale[0]);
            }
        }
    }

    /// Property: Scale should equal max|Z| / Q_max (SDS-QNT Section 5.1)
    #[test]
    fn prop_scale_formula(
        vals in prop::collection::vec(-100.0..100.0_f32, 4..=16).prop_filter("even length", |v| v.len() % 2 == 0),
        bits in 4u8..=16u8
    ) {
        let x = Array2::from_shape_vec((2, vals.len() / 2), vals).unwrap();
        let qmax = (1 << (bits - 1)) - 1;
        let eps = 1e-8;

        let result = uniform_symmetric_quantize(&x, bits, None, eps);

        let max_abs = x.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps;
        let expected_scale = max_abs / (qmax as f32);

        assert!((result.scale[0] - expected_scale).abs() < 1e-5);
    }

    /// Property: Symmetric values should quantize to opposite values
    #[test]
    fn prop_symmetric_quantization(val in 1.0..100.0_f32) {
        let x = array![[val, -val]];

        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);

        assert_eq!(result.quantized[[0, 0]], -result.quantized[[0, 1]]);
    }

    /// Property: SQ-Split should be continuous in alpha
    #[test]
    fn prop_sq_split_monotonic(
        a_val in 1.0..100.0_f32,
        b_val in 1.0..100.0_f32,
        alpha in 0.0..=1.0_f32
    ) {
        let a = Array1::from_vec(vec![a_val]);
        let b = Array1::from_vec(vec![b_val]);

        let s = sq_split(&a, &b, alpha);

        // Scale should be positive and finite
        assert!(s[0] > 0.0);
        assert!(s[0].is_finite());

        // Should match mathematical formula: A^α / B^(1-α)
        let expected = a_val.powf(alpha) / b_val.powf(1.0 - alpha);
        assert!((s[0] - expected).abs() < 1e-5);
    }

    /// Property: SQ-Unified should only depend on ratio A/B
    #[test]
    fn prop_sq_unified_ratio_invariant(
        ratio in 0.1..10.0_f32,
        scale in 0.1..10.0_f32,
        alpha in alpha_strategy()
    ) {
        // Two different (A, B) pairs with same ratio should give same s
        let a1 = Array1::from_vec(vec![ratio * scale]);
        let b1 = Array1::from_vec(vec![scale]);

        let a2 = Array1::from_vec(vec![ratio * scale * 2.0]);
        let b2 = Array1::from_vec(vec![scale * 2.0]);

        let s1 = sq_unified(&a1, &b1, alpha);
        let s2 = sq_unified(&a2, &b2, alpha);

        assert!((s1[0] - s2[0]).abs() < 1e-4);
    }

    /// Property: Higher bit-widths should have lower or equal quantization error
    #[test]
    fn prop_higher_bits_lower_error(vals in prop::collection::vec(-50.0..50.0_f32, 8..=16).prop_filter("even length", |v| v.len() % 2 == 0)) {
        let x = Array2::from_shape_vec((2, vals.len() / 2), vals).unwrap();

        let result_4bit = uniform_symmetric_quantize(&x, 4, None, 1e-8);
        let result_8bit = uniform_symmetric_quantize(&x, 8, None, 1e-8);

        let recon_4bit = dequantize(&result_4bit, None);
        let recon_8bit = dequantize(&result_8bit, None);

        let mse_4bit = (&x - &recon_4bit).mapv(|v| v.powi(2)).mean().unwrap();
        let mse_8bit = (&x - &recon_8bit).mapv(|v| v.powi(2)).mean().unwrap();

        // 8-bit should have lower or similar error to 4-bit
        assert!(mse_8bit <= mse_4bit + 1e-5);
    }
}

#[cfg(test)]
mod additional_property_tests {
    use super::*;

    #[test]
    fn test_sq_split_mathematical_identity() {
        // Test: s^split(α) = A^α / B^(1-α)
        let a = Array1::from_vec(vec![8.0, 16.0]);
        let b = Array1::from_vec(vec![2.0, 4.0]);

        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let s = sq_split(&a, &b, alpha);

            for i in 0..2 {
                let expected = a[i].powf(alpha) / b[i].powf(1.0 - alpha);
                assert_abs_diff_eq!(s[i], expected, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_sq_unified_mathematical_identity() {
        // Test: s^unified(α) = (A/B)^α
        let a = Array1::from_vec(vec![8.0, 16.0]);
        let b = Array1::from_vec(vec![2.0, 4.0]);

        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let s = sq_unified(&a, &b, alpha);

            for i in 0..2 {
                let expected = (a[i] / b[i]).powf(alpha);
                assert_abs_diff_eq!(s[i], expected, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_quantization_zero_preservation() {
        // Zero should always quantize to zero
        let x = array![[0.0, 0.0], [0.0, 0.0]];
        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);

        for &val in result.quantized.iter() {
            assert_eq!(val, 0);
        }
    }

    #[test]
    fn test_per_axis_scale_independence() {
        // Per-axis scales should be independent
        let x = array![[1.0, 100.0], [2.0, 200.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(0), 1e-8);

        assert_eq!(result.scale.len(), 2);
        // Second column (index 1) has 100x larger values than first column (index 0)
        // So scale[1] should be significantly larger than scale[0]
        assert!(result.scale[1] > result.scale[0] * 10.0);
    }
}
