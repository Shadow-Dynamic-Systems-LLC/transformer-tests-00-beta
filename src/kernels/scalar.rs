//! Scalar Reference Implementations
//!
//! These implementations serve as:
//! 1. Fallback when SIMD is unavailable
//! 2. Reference for correctness testing (SIMD must match exactly)
//! 3. Documentation of exact algorithms
//!
//! All operations follow SDS-KRN specification for determinism.

use super::traits::*;

/// Scalar kernel implementations using standard Rust operations
pub struct ScalarKernels;

impl MaxAbsReduce for ScalarKernels {
    #[inline]
    fn max_abs_f32(data: &[f32]) -> f32 {
        data.iter().map(|&x| x.abs()).fold(0.0f32, f32::max)
    }
}

impl DotProductI32 for ScalarKernels {
    #[inline]
    fn dot_i32(a: &[i32], b: &[i32]) -> i32 {
        debug_assert_eq!(a.len(), b.len(), "Dot product requires equal lengths");
        a.iter()
            .zip(b.iter())
            .map(|(&ai, &bi)| ai.wrapping_mul(bi))
            .fold(0i32, |acc, x| acc.wrapping_add(x))
    }

    #[inline]
    fn dot_i32_to_i64(a: &[i32], b: &[i32]) -> i64 {
        debug_assert_eq!(a.len(), b.len(), "Dot product requires equal lengths");
        a.iter()
            .zip(b.iter())
            .map(|(&ai, &bi)| (ai as i64) * (bi as i64))
            .sum()
    }
}

impl GemmI32 for ScalarKernels {
    fn gemv_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        in_features: usize,
        out_features: usize,
    ) {
        debug_assert_eq!(x.len(), in_features);
        debug_assert_eq!(weights.len(), in_features * out_features);
        debug_assert_eq!(out.len(), out_features);

        for j in 0..out_features {
            let mut acc: i32 = 0;
            for k in 0..in_features {
                // weights[k, j] = weights[k * out_features + j]
                acc = acc.wrapping_add(x[k].wrapping_mul(weights[k * out_features + j]));
            }
            out[j] = acc;
        }
    }

    fn gemm_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        batch: usize,
        in_features: usize,
        out_features: usize,
    ) {
        debug_assert_eq!(x.len(), batch * in_features);
        debug_assert_eq!(weights.len(), in_features * out_features);
        debug_assert_eq!(out.len(), batch * out_features);

        for i in 0..batch {
            let x_row = &x[i * in_features..(i + 1) * in_features];
            let out_row = &mut out[i * out_features..(i + 1) * out_features];
            Self::gemv_i32(x_row, weights, out_row, in_features, out_features);
        }
    }
}

impl QuantizeKernel for ScalarKernels {
    fn quantize_f32_to_i32(x: &[f32], out: &mut [i32], scale: f32, qmax: i32) {
        debug_assert_eq!(x.len(), out.len());

        let inv_scale = 1.0 / scale;
        let qmax_f = qmax as f32;
        let neg_qmax_f = -qmax_f;

        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            let scaled = xi * inv_scale;
            let rounded = scaled.round();
            let clamped = rounded.clamp(neg_qmax_f, qmax_f);
            *oi = clamped as i32;
        }
    }

    fn dequantize_i32_to_f32(q: &[i32], out: &mut [f32], scale: f32) {
        debug_assert_eq!(q.len(), out.len());

        for (qi, oi) in q.iter().zip(out.iter_mut()) {
            *oi = (*qi as f32) * scale;
        }
    }
}

impl ScaleKernel for ScalarKernels {
    fn div_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        debug_assert_eq!(x.len(), out.len());
        debug_assert!(!scales.is_empty());
        debug_assert!(stride > 0);

        for (i, (xi, oi)) in x.iter().zip(out.iter_mut()).enumerate() {
            let scale_idx = (i / stride) % scales.len();
            *oi = xi / scales[scale_idx];
        }
    }

    fn mul_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        debug_assert_eq!(x.len(), out.len());
        debug_assert!(!scales.is_empty());
        debug_assert!(stride > 0);

        for (i, (xi, oi)) in x.iter().zip(out.iter_mut()).enumerate() {
            let scale_idx = (i / stride) % scales.len();
            *oi = xi * scales[scale_idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_max_abs_basic() {
        assert_eq!(ScalarKernels::max_abs_f32(&[]), 0.0);
        assert_eq!(ScalarKernels::max_abs_f32(&[1.0]), 1.0);
        assert_eq!(ScalarKernels::max_abs_f32(&[-1.0]), 1.0);
        assert_eq!(ScalarKernels::max_abs_f32(&[1.0, -2.0, 3.0, -4.0]), 4.0);
        assert_eq!(ScalarKernels::max_abs_f32(&[-5.0, 2.0, -1.0]), 5.0);
    }

    #[test]
    fn test_max_abs_eps() {
        let eps = 1e-8;
        assert_eq!(ScalarKernels::max_abs_f32_eps(&[], eps), eps);
        assert_eq!(ScalarKernels::max_abs_f32_eps(&[0.0, 0.0], eps), eps);
    }

    #[test]
    fn test_dot_i32_basic() {
        assert_eq!(ScalarKernels::dot_i32(&[], &[]), 0);
        assert_eq!(ScalarKernels::dot_i32(&[1], &[2]), 2);
        assert_eq!(ScalarKernels::dot_i32(&[1, 2, 3], &[4, 5, 6]), 32); // 4+10+18
        assert_eq!(ScalarKernels::dot_i32(&[-1, 2, -3], &[4, -5, 6]), -32); // -4-10-18
    }

    #[test]
    fn test_dot_i32_to_i64() {
        // Test with values that would overflow i32 if accumulated
        let a = vec![100_000i32; 100];
        let b = vec![100_000i32; 100];
        let result = ScalarKernels::dot_i32_to_i64(&a, &b);
        assert_eq!(result, 100_000i64 * 100_000 * 100); // 1e12
    }

    #[test]
    fn test_gemv_basic() {
        // 2x3 matrix: [[1,2,3],[4,5,6]]
        // x = [1, 2]
        // out = x @ W = [1*1+2*4, 1*2+2*5, 1*3+2*6] = [9, 12, 15]
        let x = vec![1, 2];
        let weights = vec![1, 2, 3, 4, 5, 6]; // row-major
        let mut out = vec![0; 3];
        ScalarKernels::gemv_i32(&x, &weights, &mut out, 2, 3);
        assert_eq!(out, vec![9, 12, 15]);
    }

    #[test]
    fn test_gemm_batch() {
        // batch=2, in=2, out=2
        // W = [[1,2],[3,4]] (2x2)
        // X = [[1,0],[0,1]] (2x2, identity-like)
        let x = vec![1, 0, 0, 1];
        let weights = vec![1, 2, 3, 4];
        let mut out = vec![0; 4];
        ScalarKernels::gemm_i32(&x, &weights, &mut out, 2, 2, 2);
        // Row 0: [1,0] @ [[1,2],[3,4]] = [1, 2]
        // Row 1: [0,1] @ [[1,2],[3,4]] = [3, 4]
        assert_eq!(out, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_quantize_basic() {
        let x = vec![0.5, -0.3, 1.2, -1.5];
        let mut out = vec![0; 4];
        let scale = 0.01;
        let qmax = 127;

        ScalarKernels::quantize_f32_to_i32(&x, &mut out, scale, qmax);

        // 0.5 / 0.01 = 50
        // -0.3 / 0.01 = -30
        // 1.2 / 0.01 = 120
        // -1.5 / 0.01 = -150, clamp to -127
        assert_eq!(out[0], 50);
        assert_eq!(out[1], -30);
        assert_eq!(out[2], 120);
        assert_eq!(out[3], -127);
    }

    #[test]
    fn test_dequantize_basic() {
        let q = vec![50, -30, 120, -127];
        let mut out = vec![0.0; 4];
        let scale = 0.01;

        ScalarKernels::dequantize_i32_to_f32(&q, &mut out, scale);

        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - (-0.3)).abs() < 1e-6);
        assert!((out[2] - 1.2).abs() < 1e-6);
        assert!((out[3] - (-1.27)).abs() < 1e-6);
    }

    #[test]
    fn test_scale_broadcast_div() {
        let x = vec![10.0, 20.0, 30.0, 40.0];
        let scales = vec![2.0, 4.0];
        let mut out = vec![0.0; 4];

        // stride=2: first 2 elements use scales[0], next 2 use scales[1]
        ScalarKernels::div_broadcast_f32(&x, &scales, &mut out, 2);
        assert_eq!(out, vec![5.0, 10.0, 7.5, 10.0]);
    }

    #[test]
    fn test_scale_broadcast_mul() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let scales = vec![2.0, 3.0];
        let mut out = vec![0.0; 4];

        // stride=1: each element uses scales[i % 2]
        ScalarKernels::mul_broadcast_f32(&x, &scales, &mut out, 1);
        assert_eq!(out, vec![2.0, 6.0, 6.0, 12.0]);
    }

    #[test]
    fn test_quantize_dequantize_roundtrip() {
        // Test that quantize -> dequantize produces bounded error
        let x = vec![0.5, -0.3, 0.8, -0.1, 0.0];
        let scale = 0.01;
        let qmax = 127;

        let mut quantized = vec![0; x.len()];
        let mut reconstructed = vec![0.0; x.len()];

        ScalarKernels::quantize_f32_to_i32(&x, &mut quantized, scale, qmax);
        ScalarKernels::dequantize_i32_to_f32(&quantized, &mut reconstructed, scale);

        // Error should be bounded by scale/2
        for (orig, recon) in x.iter().zip(reconstructed.iter()) {
            let error = (orig - recon).abs();
            assert!(
                error <= scale / 2.0 + 1e-6,
                "Error {} exceeds bound {} for value {}",
                error,
                scale / 2.0,
                orig
            );
        }
    }

    #[test]
    fn test_determinism() {
        // SDS-KRN §11.4: identical inputs must produce bit-identical outputs
        let data: Vec<f32> = (0..100).map(|i| (i as f32) * 0.01 - 0.5).collect();

        let r1 = ScalarKernels::max_abs_f32(&data);
        let r2 = ScalarKernels::max_abs_f32(&data);
        assert_eq!(r1.to_bits(), r2.to_bits(), "Results must be bit-identical");

        let a: Vec<i32> = (0..100).map(|i| (i as i32) - 50).collect();
        let b: Vec<i32> = (0..100).map(|i| (i as i32) * 2).collect();

        let d1 = ScalarKernels::dot_i32(&a, &b);
        let d2 = ScalarKernels::dot_i32(&a, &b);
        assert_eq!(d1, d2, "Dot product must be deterministic");
    }
}
