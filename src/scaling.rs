//! Scaling Laws for SDS Quantization
//!
//! Implements SDS-QNT Section 6: Scaling Laws
//!
//! ## Mathematical Definitions
//!
//! ### SQ-Split (SDS-QNT Section 6.1)
//! ```text
//! s^{split}_j(α) = A_j^α / B_j^{1-α}
//! ```
//! where:
//! - A_j = max|X_{:,j}| (activation channel maximum)
//! - B_j = max|W_{:,j}| (weight channel maximum)
//! - α ∈ [0,1]
//!
//! ### SQ-Unified (SDS-QNT Section 6.2)
//! ```text
//! s^{unified}_j(α) = (A_j / B_j)^α
//! ```
//! where parameters are the same as SQ-Split

use ndarray::Array1;

/// SQ-Split Scaling Law (SDS-QNT Section 6.1)
///
/// Mathematical Definition:
/// ```text
/// s^{split}_j(α) = A_j^α / B_j^{1-α}
/// ```
///
/// # Arguments
/// * `a` - Per-channel activation maxima (A_j)
/// * `b` - Per-channel weight maxima (B_j)
/// * `alpha` - Scaling parameter α ∈ [0,1]
///
/// # Returns
/// Array of scale factors s_j for each channel
///
/// # Panics
/// Panics if alpha is not in [0.0, 1.0]
///
/// # Example
/// ```
/// use ndarray::array;
/// use sds_quantization::scaling::sq_split;
///
/// let a = array![2.0, 4.0];
/// let b = array![1.0, 2.0];
/// let alpha = 0.5;
/// let scales = sq_split(&a, &b, alpha);
/// ```
pub fn sq_split(a: &Array1<f32>, b: &Array1<f32>, alpha: f32) -> Array1<f32> {
    assert!(
        (0.0..=1.0).contains(&alpha),
        "alpha must be in [0.0, 1.0], got {}",
        alpha
    );
    assert_eq!(
        a.len(),
        b.len(),
        "a and b must have same length, got {} and {}",
        a.len(),
        b.len()
    );

    // s^{split}_j(α) = A_j^α / B_j^{1-α}
    a.mapv(|x| x.powf(alpha)) / b.mapv(|x| x.powf(1.0 - alpha))
}

/// SQ-Unified Scaling Law (SDS-QNT Section 6.2)
///
/// Mathematical Definition:
/// ```text
/// s^{unified}_j(α) = (A_j / B_j)^α
/// ```
///
/// # Arguments
/// * `a` - Per-channel activation maxima (A_j)
/// * `b` - Per-channel weight maxima (B_j)
/// * `alpha` - Scaling parameter α ∈ [0,1]
///
/// # Returns
/// Array of scale factors s_j for each channel
///
/// # Panics
/// Panics if alpha is not in [0.0, 1.0]
///
/// # Example
/// ```
/// use ndarray::array;
/// use sds_quantization::scaling::sq_unified;
///
/// let a = array![2.0, 4.0];
/// let b = array![1.0, 2.0];
/// let alpha = 0.5;
/// let scales = sq_unified(&a, &b, alpha);
/// ```
pub fn sq_unified(a: &Array1<f32>, b: &Array1<f32>, alpha: f32) -> Array1<f32> {
    assert!(
        (0.0..=1.0).contains(&alpha),
        "alpha must be in [0.0, 1.0], got {}",
        alpha
    );
    assert_eq!(
        a.len(),
        b.len(),
        "a and b must have same length, got {} and {}",
        a.len(),
        b.len()
    );

    // s^{unified}_j(α) = (A_j / B_j)^α
    (a / b).mapv(|x| x.powf(alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_sq_split_mathematical_definition() {
        // Test against exact mathematical formula: s = A^α / B^{1-α}
        let a = array![2.0, 4.0, 8.0];
        let b = array![1.0, 2.0, 4.0];
        let alpha = 0.5;

        let result = sq_split(&a, &b, alpha);

        // Manual calculation: A^0.5 / B^0.5 = sqrt(A/B)
        let expected = array![
            (2.0_f32).powf(0.5) / (1.0_f32).powf(0.5),
            (4.0_f32).powf(0.5) / (2.0_f32).powf(0.5),
            (8.0_f32).powf(0.5) / (4.0_f32).powf(0.5),
        ];

        for i in 0..3 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_sq_split_alpha_zero() {
        // When α = 0: s = A^0 / B^1 = 1 / B
        let a = array![2.0, 4.0];
        let b = array![1.0, 2.0];

        let result = sq_split(&a, &b, 0.0);
        let expected = array![1.0, 0.5];

        for i in 0..2 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_sq_split_alpha_one() {
        // When α = 1: s = A^1 / B^0 = A
        let a = array![2.0, 4.0];
        let b = array![1.0, 2.0];

        let result = sq_split(&a, &b, 1.0);
        let expected = array![2.0, 4.0];

        for i in 0..2 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_sq_unified_mathematical_definition() {
        // Test against exact mathematical formula: s = (A/B)^α
        let a = array![4.0, 9.0, 16.0];
        let b = array![2.0, 3.0, 4.0];
        let alpha = 0.5;

        let result = sq_unified(&a, &b, alpha);

        // Manual calculation: (A/B)^0.5 = sqrt(A/B)
        let expected = array![
            (4.0 / 2.0_f32).powf(0.5),
            (9.0 / 3.0_f32).powf(0.5),
            (16.0 / 4.0_f32).powf(0.5),
        ];

        for i in 0..3 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_sq_unified_alpha_zero() {
        // When α = 0: s = (A/B)^0 = 1
        let a = array![2.0, 4.0];
        let b = array![1.0, 2.0];

        let result = sq_unified(&a, &b, 0.0);
        let expected = array![1.0, 1.0];

        for i in 0..2 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_sq_unified_alpha_one() {
        // When α = 1: s = (A/B)^1 = A/B
        let a = array![4.0, 6.0];
        let b = array![2.0, 3.0];

        let result = sq_unified(&a, &b, 1.0);
        let expected = array![2.0, 2.0];

        for i in 0..2 {
            assert_abs_diff_eq!(result[i], expected[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_scaling_invariance() {
        // Both scaling methods should preserve XW product after rescaling
        let a = array![2.0, 4.0];
        let b = array![1.0, 2.0];
        let alpha = 0.5;

        let s_split = sq_split(&a, &b, alpha);
        let s_unified = sq_unified(&a, &b, alpha);

        // After scaling: X' = X/s, W' = W*s
        // Product: X'W' = (X/s)(W*s) = XW (invariant)
        for i in 0..2 {
            let x_scaled_split = a[i] / s_split[i];
            let w_scaled_split = b[i] * s_split[i];
            let product_split = x_scaled_split * w_scaled_split;

            let x_scaled_unified = a[i] / s_unified[i];
            let w_scaled_unified = b[i] * s_unified[i];
            let product_unified = x_scaled_unified * w_scaled_unified;

            // Original product
            let original = a[i] * b[i];

            assert_abs_diff_eq!(product_split, original, epsilon = 1e-5);
            assert_abs_diff_eq!(product_unified, original, epsilon = 1e-5);
        }
    }

    #[test]
    #[should_panic(expected = "alpha must be in [0.0, 1.0]")]
    fn test_sq_split_invalid_alpha_negative() {
        let a = array![1.0];
        let b = array![1.0];
        sq_split(&a, &b, -0.1);
    }

    #[test]
    #[should_panic(expected = "alpha must be in [0.0, 1.0]")]
    fn test_sq_split_invalid_alpha_large() {
        let a = array![1.0];
        let b = array![1.0];
        sq_split(&a, &b, 1.1);
    }

    #[test]
    #[should_panic(expected = "alpha must be in [0.0, 1.0]")]
    fn test_sq_unified_invalid_alpha() {
        let a = array![1.0];
        let b = array![1.0];
        sq_unified(&a, &b, 2.0);
    }

    #[test]
    #[should_panic(expected = "a and b must have same length")]
    fn test_sq_split_mismatched_lengths() {
        let a = array![1.0, 2.0];
        let b = array![1.0];
        sq_split(&a, &b, 0.5);
    }

    #[test]
    #[should_panic(expected = "a and b must have same length")]
    fn test_sq_unified_mismatched_lengths() {
        let a = array![1.0];
        let b = array![1.0, 2.0];
        sq_unified(&a, &b, 0.5);
    }
}
