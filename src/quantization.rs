//! Uniform Symmetric Quantization
//!
//! Implements SDS-QNT Section 5: Quantization Operators
//!
//! ## Mathematical Definition (SDS-QNT Section 5.1)
//!
//! For any tensor Z and k-bit quantization:
//! ```text
//! Q_max = 2^{k-1} - 1
//! S(Z) = max|Z| / Q_max
//! Z^{(q)} = clip(round(Z / S(Z)), -Q_max, Q_max)
//! Ẑ = Z^{(q)} · S(Z)
//! ```

use ndarray::{Array2, Axis};
use crate::kernels::Dispatch;

/// Result of quantization operation
#[derive(Debug, Clone)]
pub struct QuantizationResult {
    /// Quantized integer tensor
    pub quantized: Array2<i32>,
    /// Scale factor(s) used for quantization
    pub scale: Vec<f32>,
}

/// Uniform k-bit Symmetric Quantizer (SDS-QNT Section 5.1)
///
/// Mathematical Definition:
/// ```text
/// Q_max = 2^{k-1} - 1
/// S(Z) = max|Z| / Q_max
/// Z^{(q)} = clip(round(Z / S(Z)), -Q_max, Q_max)
/// ```
///
/// # Arguments
/// * `x` - Input tensor to quantize
/// * `bits` - Number of bits for quantization (k)
/// * `axis` - Optional axis for per-axis quantization (None for global)
/// * `eps` - Epsilon to avoid division by zero
///
/// # Returns
/// `QuantizationResult` containing quantized integers and scale factors
///
/// # Example
/// ```
/// use ndarray::array;
/// use sds_quantization::quantization::uniform_symmetric_quantize;
///
/// let x = array![[1.0, 2.0], [3.0, 4.0]];
/// let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
/// let reconstructed = result.quantized.mapv(|v| v as f32) * result.scale[0];
/// ```
pub fn uniform_symmetric_quantize(
    x: &Array2<f32>,
    bits: u8,
    axis: Option<usize>,
    eps: f32,
) -> QuantizationResult {
    assert!(bits > 1 && bits <= 31, "bits must be in range (1, 31]");

    // Q_max = 2^{k-1} - 1
    let qmax = (1 << (bits - 1)) - 1;
    let qmax_f32 = qmax as f32;

    match axis {
        None => {
            // Global quantization: S(Z) = max|Z| / Q_max
            // Use SIMD-accelerated max_abs when array is contiguous
            let max_abs = if let Some(slice) = x.as_slice() {
                Dispatch::max_abs_f32_eps(slice, eps)
            } else {
                x.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
            };
            let scale = max_abs / qmax_f32;

            // Z^{(q)} = clip(round(Z / S(Z)), -Q_max, Q_max)
            let quantized = x.mapv(|v| {
                let scaled = (v / scale).round();
                scaled.clamp(-qmax_f32, qmax_f32) as i32
            });

            QuantizationResult {
                quantized,
                scale: vec![scale],
            }
        }
        Some(ax) => {
            assert!(
                ax < 2,
                "axis must be 0 or 1 for 2D arrays, got {}",
                ax
            );

            // Per-axis quantization
            let max_abs = x
                .map_axis(Axis(ax), |view| {
                    view.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) + eps
                })
                .to_vec();

            let scales: Vec<f32> = max_abs.iter().map(|&m| m / qmax_f32).collect();

            // Quantize with per-axis scales.
            // Reducing along axis 0 yields one scale per COLUMN; reducing
            // along axis 1 yields one scale per ROW. Apply accordingly.
            let quantized = if ax == 0 {
                // Per-column scaling (axis 0 was reduced)
                let mut result = Array2::zeros(x.dim());
                for (j, mut col) in result.axis_iter_mut(Axis(1)).enumerate() {
                    let scale = scales[j];
                    for (i, elem) in col.iter_mut().enumerate() {
                        let scaled = (x[[i, j]] / scale).round();
                        *elem = scaled.clamp(-qmax_f32, qmax_f32) as i32;
                    }
                }
                result
            } else {
                // Per-row scaling (axis 1 was reduced)
                let mut result = Array2::zeros(x.dim());
                for (i, mut row) in result.axis_iter_mut(Axis(0)).enumerate() {
                    let scale = scales[i];
                    for (j, elem) in row.iter_mut().enumerate() {
                        let scaled = (x[[i, j]] / scale).round();
                        *elem = scaled.clamp(-qmax_f32, qmax_f32) as i32;
                    }
                }
                result
            };

            QuantizationResult {
                quantized,
                scale: scales,
            }
        }
    }
}

/// Dequantize tensor using scale factors
///
/// Mathematical Definition:
/// ```text
/// Ẑ = Z^{(q)} · S(Z)
/// ```
///
/// # Arguments
/// * `result` - Quantization result containing quantized values and scales
/// * `axis` - Optional axis (must match the axis used in quantization)
///
/// # Returns
/// Reconstructed tensor Ẑ
pub fn dequantize(result: &QuantizationResult, axis: Option<usize>) -> Array2<f32> {
    match axis {
        None => {
            // Global dequantization
            result.quantized.mapv(|v| v as f32 * result.scale[0])
        }
        Some(ax) => {
            assert!(ax < 2, "axis must be 0 or 1 for 2D arrays");

            let mut reconstructed = Array2::zeros(result.quantized.dim());

            // Scale layout must mirror `uniform_symmetric_quantize`:
            // axis 0 reduced → per-column scales; axis 1 reduced → per-row scales.
            if ax == 0 {
                // Per-column dequantization (axis 0 was reduced)
                for (j, mut col) in reconstructed.axis_iter_mut(Axis(1)).enumerate() {
                    let scale = result.scale[j];
                    for (i, elem) in col.iter_mut().enumerate() {
                        *elem = result.quantized[[i, j]] as f32 * scale;
                    }
                }
            } else {
                // Per-row dequantization (axis 1 was reduced)
                for (i, mut row) in reconstructed.axis_iter_mut(Axis(0)).enumerate() {
                    let scale = result.scale[i];
                    for (j, elem) in row.iter_mut().enumerate() {
                        *elem = result.quantized[[i, j]] as f32 * scale;
                    }
                }
            }

            reconstructed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_quantization_mathematical_definition() {
        // Test against exact mathematical formula for 8-bit quantization
        let x = array![[127.0, -127.0], [63.5, -63.5]];
        let bits = 8;

        let result = uniform_symmetric_quantize(&x, bits, None, 1e-8);

        // Q_max = 2^7 - 1 = 127
        let expected_qmax = 127;
        assert_eq!(result.quantized[[0, 0]], expected_qmax);
        assert_eq!(result.quantized[[0, 1]], -expected_qmax);

        // Verify scale: S(Z) = max|Z| / Q_max = 127 / 127 = 1.0
        assert_abs_diff_eq!(result.scale[0], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_quantization_reconstruction() {
        // Test that Ẑ = Z^{(q)} · S(Z) ≈ Z
        let x = array![[1.5, 2.7], [3.2, 4.1]];
        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
        let reconstructed = dequantize(&result, None);

        // Check reconstruction is close to original
        for i in 0..2 {
            for j in 0..2 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                // Quantization error should be bounded by scale / 2
                assert!(error <= result.scale[0] / 2.0 + 1e-5);
            }
        }
    }

    #[test]
    fn test_quantization_clipping() {
        // Test that values are clipped to [-Q_max, Q_max]
        let bits = 8;
        let qmax = (1 << (bits - 1)) - 1; // 127

        let x = array![[1000.0, -1000.0], [100.0, -100.0]];
        let result = uniform_symmetric_quantize(&x, bits, None, 1e-8);

        // All quantized values should be within [-127, 127]
        for &val in result.quantized.iter() {
            assert!(val >= -qmax && val <= qmax);
        }
    }

    #[test]
    fn test_per_axis_quantization_axis_0() {
        // Test per-column quantization (reduce along axis 0 = rows)
        let x = array![[1.0, 10.0], [2.0, 20.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(0), 1e-8);

        // Should have 2 scales (one per column, after reducing rows)
        assert_eq!(result.scale.len(), 2);

        // First column max is 2.0, second column max is 20.0
        assert_abs_diff_eq!(result.scale[0], 2.0 / 127.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.scale[1], 20.0 / 127.0, epsilon = 1e-6);
    }

    #[test]
    fn test_per_axis_quantization_axis_1() {
        // Test per-row quantization (reduce along axis 1 = columns)
        let x = array![[1.0, 2.0], [10.0, 20.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(1), 1e-8);

        // Should have 2 scales (one per row, after reducing columns)
        assert_eq!(result.scale.len(), 2);

        // First row max is 2.0, second row max is 20.0
        assert_abs_diff_eq!(result.scale[0], 2.0 / 127.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.scale[1], 20.0 / 127.0, epsilon = 1e-6);
    }

    #[test]
    fn test_per_axis_dequantization() {
        let x = array![[1.0, 10.0], [2.0, 20.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(1), 1e-8);
        let reconstructed = dequantize(&result, Some(1));

        // Axis 1 reduced → per-row scales; error bound uses the row's scale
        for i in 0..2 {
            for j in 0..2 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                assert!(error <= result.scale[i] / 2.0 + 1e-5);
            }
        }
    }

    #[test]
    fn test_per_axis_quantization_non_square_axis_0() {
        // 3x2: axis 0 reduced → 2 per-column scales
        let x = array![[1.0, 100.0], [2.0, 3.0], [0.5, 50.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(0), 1e-8);
        assert_eq!(result.scale.len(), 2);

        let reconstructed = dequantize(&result, Some(0));
        for i in 0..3 {
            for j in 0..2 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                assert!(
                    error <= result.scale[j] / 2.0 + 1e-5,
                    "element ({}, {}): {} vs {}",
                    i,
                    j,
                    x[[i, j]],
                    reconstructed[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_per_axis_quantization_non_square_axis_1() {
        // 2x3: axis 1 reduced → 2 per-row scales
        let x = array![[1.0, 2.0, 3.0], [10.0, 200.0, 30.0]];
        let result = uniform_symmetric_quantize(&x, 8, Some(1), 1e-8);
        assert_eq!(result.scale.len(), 2);

        let reconstructed = dequantize(&result, Some(1));
        for i in 0..2 {
            for j in 0..3 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                assert!(
                    error <= result.scale[i] / 2.0 + 1e-5,
                    "element ({}, {}): {} vs {}",
                    i,
                    j,
                    x[[i, j]],
                    reconstructed[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_different_bit_widths() {
        let x = array![[1.0, 2.0], [3.0, 4.0]];

        for bits in [4, 8, 16] {
            let result = uniform_symmetric_quantize(&x, bits, None, 1e-8);
            let qmax = (1 << (bits - 1)) - 1;

            // Verify Q_max is correct
            for &val in result.quantized.iter() {
                assert!(val >= -qmax && val <= qmax);
            }

            // Verify scale formula: S(Z) = max|Z| / Q_max
            let max_val = 4.0;
            let expected_scale = max_val / (qmax as f32);
            assert_abs_diff_eq!(result.scale[0], expected_scale, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_symmetric_property() {
        // Test that quantization is symmetric around zero
        let x = array![[5.0, -5.0], [10.0, -10.0]];
        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);

        // Symmetric values should have opposite quantized values
        assert_eq!(result.quantized[[0, 0]], -result.quantized[[0, 1]]);
        assert_eq!(result.quantized[[1, 0]], -result.quantized[[1, 1]]);
    }

    #[test]
    fn test_eps_prevents_division_by_zero() {
        // Test that eps prevents division by zero for zero tensor
        let x = array![[0.0, 0.0], [0.0, 0.0]];
        let eps = 1e-8;
        let result = uniform_symmetric_quantize(&x, 8, None, eps);

        // Scale should be eps / Q_max
        let qmax = 127.0;
        assert_abs_diff_eq!(result.scale[0], eps / qmax, epsilon = 1e-10);

        // All quantized values should be 0
        for &val in result.quantized.iter() {
            assert_eq!(val, 0);
        }
    }

    #[test]
    fn test_quantization_error_bound() {
        // Test that quantization error is bounded
        // Error should be at most scale / 2 (due to rounding)
        let x = array![[1.23, 4.56], [7.89, 10.11]];
        let result = uniform_symmetric_quantize(&x, 8, None, 1e-8);
        let reconstructed = dequantize(&result, None);

        for i in 0..2 {
            for j in 0..2 {
                let error = (x[[i, j]] - reconstructed[[i, j]]).abs();
                assert!(error <= result.scale[0] / 2.0 + 1e-5);
            }
        }
    }

    #[test]
    #[should_panic(expected = "bits must be in range (1, 31]")]
    fn test_invalid_bits_too_small() {
        let x = array![[1.0]];
        uniform_symmetric_quantize(&x, 1, None, 1e-8);
    }

    #[test]
    #[should_panic(expected = "bits must be in range (1, 31]")]
    fn test_invalid_bits_too_large() {
        let x = array![[1.0]];
        uniform_symmetric_quantize(&x, 32, None, 1e-8);
    }

    #[test]
    #[should_panic(expected = "axis must be 0 or 1 for 2D arrays")]
    fn test_invalid_axis() {
        let x = array![[1.0]];
        uniform_symmetric_quantize(&x, 8, Some(2), 1e-8);
    }
}
