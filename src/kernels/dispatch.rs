//! Runtime Dispatch to Optimal Kernel Implementation
//!
//! Selects between scalar, SSE4, and AVX2 implementations based on
//! CPU capabilities detected at runtime.
//!
//! # Design
//!
//! - Uses `#[inline]` for zero-cost abstraction
//! - Platform-specific dispatch via `#[cfg]` gates
//! - Falls back to scalar on non-x86 architectures

use super::scalar::ScalarKernels;
use super::traits::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::detect::{detect_simd_level, SimdLevel};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::avx2::Avx2Kernels;

/// Runtime dispatch wrapper for kernel operations
///
/// Automatically selects the optimal implementation based on CPU features.
///
/// # Example
///
/// ```rust,ignore
/// use sds_quantization::kernels::Dispatch;
///
/// let data = vec![1.0, -2.0, 3.0, -4.0];
/// let max_val = Dispatch::max_abs_f32(&data);
/// assert_eq!(max_val, 4.0);
/// ```
pub struct Dispatch;

impl Dispatch {
    // ========================================================================
    // MaxAbsReduce
    // ========================================================================

    /// Find maximum absolute value in a slice
    ///
    /// Runtime dispatch to AVX2/scalar based on CPU capabilities.
    #[inline]
    pub fn max_abs_f32(data: &[f32]) -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::max_abs_f32(data),
                _ => ScalarKernels::max_abs_f32(data),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::max_abs_f32(data)
        }
    }

    /// Find maximum absolute value with epsilon floor
    #[inline]
    pub fn max_abs_f32_eps(data: &[f32], eps: f32) -> f32 {
        Self::max_abs_f32(data) + eps
    }

    // ========================================================================
    // DotProductI32
    // ========================================================================

    /// Integer dot product with 32-bit accumulation
    ///
    /// Per SDS-KRN §8-9: uses ≥32-bit accumulators.
    #[inline]
    pub fn dot_i32(a: &[i32], b: &[i32]) -> i32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::dot_i32(a, b),
                _ => ScalarKernels::dot_i32(a, b),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::dot_i32(a, b)
        }
    }

    /// Integer dot product with 64-bit accumulation for overflow safety
    #[inline]
    pub fn dot_i32_to_i64(a: &[i32], b: &[i32]) -> i64 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::dot_i32_to_i64(a, b),
                _ => ScalarKernels::dot_i32_to_i64(a, b),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::dot_i32_to_i64(a, b)
        }
    }

    // ========================================================================
    // GemmI32
    // ========================================================================

    /// Matrix-vector multiply: out = x @ W
    #[inline]
    pub fn gemv_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        in_features: usize,
        out_features: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => {
                    Avx2Kernels::gemv_i32(x, weights, out, in_features, out_features)
                }
                _ => ScalarKernels::gemv_i32(x, weights, out, in_features, out_features),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::gemv_i32(x, weights, out, in_features, out_features)
        }
    }

    /// Batched matrix multiply: out = X @ W
    #[inline]
    pub fn gemm_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        batch: usize,
        in_features: usize,
        out_features: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => {
                    Avx2Kernels::gemm_i32(x, weights, out, batch, in_features, out_features)
                }
                _ => ScalarKernels::gemm_i32(x, weights, out, batch, in_features, out_features),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::gemm_i32(x, weights, out, batch, in_features, out_features)
        }
    }

    // ========================================================================
    // QuantizeKernel
    // ========================================================================

    /// Quantize f32 values to i32
    #[inline]
    pub fn quantize_f32_to_i32(x: &[f32], out: &mut [i32], scale: f32, qmax: i32) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::quantize_f32_to_i32(x, out, scale, qmax),
                _ => ScalarKernels::quantize_f32_to_i32(x, out, scale, qmax),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::quantize_f32_to_i32(x, out, scale, qmax)
        }
    }

    /// Dequantize i32 values to f32
    #[inline]
    pub fn dequantize_i32_to_f32(q: &[i32], out: &mut [f32], scale: f32) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::dequantize_i32_to_f32(q, out, scale),
                _ => ScalarKernels::dequantize_i32_to_f32(q, out, scale),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::dequantize_i32_to_f32(q, out, scale)
        }
    }

    // ========================================================================
    // ScaleKernel
    // ========================================================================

    /// Divide with broadcast
    #[inline]
    pub fn div_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::div_broadcast_f32(x, scales, out, stride),
                _ => ScalarKernels::div_broadcast_f32(x, scales, out, stride),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::div_broadcast_f32(x, scales, out, stride)
        }
    }

    /// Multiply with broadcast
    #[inline]
    pub fn mul_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match detect_simd_level() {
                SimdLevel::Avx2 => Avx2Kernels::mul_broadcast_f32(x, scales, out, stride),
                _ => ScalarKernels::mul_broadcast_f32(x, scales, out, stride),
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            ScalarKernels::mul_broadcast_f32(x, scales, out, stride)
        }
    }

    // ========================================================================
    // Utility
    // ========================================================================

    /// Get the current SIMD level being used
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn simd_level() -> SimdLevel {
        detect_simd_level()
    }

    /// Get the current SIMD level (non-x86 always returns description)
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    pub fn simd_level_name() -> &'static str {
        "scalar"
    }

    /// Get human-readable SIMD level name
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn simd_level_name() -> &'static str {
        match detect_simd_level() {
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Sse4 => "sse4.1",
            SimdLevel::Scalar => "scalar",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dispatch_max_abs() {
        let data = vec![1.0, -2.0, 3.0, -4.0, 5.0];
        assert_eq!(Dispatch::max_abs_f32(&data), 5.0);
    }

    #[test]
    fn test_dispatch_dot_i32() {
        let a = vec![1, 2, 3, 4];
        let b = vec![4, 3, 2, 1];
        assert_eq!(Dispatch::dot_i32(&a, &b), 20); // 4+6+6+4
    }

    #[test]
    fn test_dispatch_gemv() {
        let x = vec![1, 2];
        let weights = vec![1, 2, 3, 4, 5, 6];
        let mut out = vec![0; 3];
        Dispatch::gemv_i32(&x, &weights, &mut out, 2, 3);
        assert_eq!(out, vec![9, 12, 15]);
    }

    #[test]
    fn test_dispatch_matches_scalar() {
        // Verify dispatch produces same results as scalar
        let data: Vec<f32> = (0..100).map(|i| (i as f32) * 0.1 - 5.0).collect();

        let dispatch_result = Dispatch::max_abs_f32(&data);
        let scalar_result = ScalarKernels::max_abs_f32(&data);

        assert!(
            (dispatch_result - scalar_result).abs() < 1e-6,
            "Dispatch must match scalar"
        );
    }

    #[test]
    fn test_simd_level_name() {
        let name = Dispatch::simd_level_name();
        assert!(
            name == "avx2" || name == "sse4.1" || name == "scalar",
            "Unexpected SIMD level: {}",
            name
        );
        println!("Current SIMD level: {}", name);
    }
}
