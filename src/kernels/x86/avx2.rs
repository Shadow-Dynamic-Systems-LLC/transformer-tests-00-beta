//! AVX2 SIMD Kernel Implementations
//!
//! Uses 256-bit vectors (8× f32 or 8× i32) for accelerated computation.
//!
//! All public functions are safe to call, but internally use `unsafe` blocks
//! with `#[target_feature(enable = "avx2")]` for the actual SIMD operations.
//!
//! # Safety
//!
//! Callers must ensure AVX2 is available before calling these functions.
//! Use `detect_simd_level() == SimdLevel::Avx2` to check.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;

use super::super::scalar::ScalarKernels;
use super::super::traits::*;

/// AVX2-optimized kernel implementations
pub struct Avx2Kernels;

// ============================================================================
// Internal unsafe implementations with target_feature
// ============================================================================

#[target_feature(enable = "avx2")]
unsafe fn avx2_max_abs_f32(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    let len = data.len();
    let ptr = data.as_ptr();

    // Sign bit mask: -0.0 has all zeros except sign bit
    // andnot(mask, x) clears the sign bit, giving |x|
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut max_vec = _mm256_setzero_ps();

    // Process 8 elements at a time
    let chunks = len / 8;
    for i in 0..chunks {
        let v = _mm256_loadu_ps(ptr.add(i * 8));
        let abs_v = _mm256_andnot_ps(sign_mask, v);
        max_vec = _mm256_max_ps(max_vec, abs_v);
    }

    // Horizontal max reduction across 8 lanes
    let hi = _mm256_permute2f128_ps(max_vec, max_vec, 1);
    max_vec = _mm256_max_ps(max_vec, hi);

    let shuffled = _mm256_shuffle_ps(max_vec, max_vec, 0b01_00_11_10);
    max_vec = _mm256_max_ps(max_vec, shuffled);

    let shuffled = _mm256_shuffle_ps(max_vec, max_vec, 0b00_00_00_01);
    max_vec = _mm256_max_ps(max_vec, shuffled);

    let mut result = _mm256_cvtss_f32(max_vec);

    // Handle remainder with scalar code
    for i in (chunks * 8)..len {
        let abs_val = (*ptr.add(i)).abs();
        if abs_val > result {
            result = abs_val;
        }
    }

    result
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_i32(a: &[i32], b: &[i32]) -> i32 {
    let len = a.len();
    if len == 0 {
        return 0;
    }

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut acc = _mm256_setzero_si256();

    // Process 8 elements at a time
    let chunks = len / 8;
    for i in 0..chunks {
        let va = _mm256_loadu_si256(a_ptr.add(i * 8) as *const __m256i);
        let vb = _mm256_loadu_si256(b_ptr.add(i * 8) as *const __m256i);
        let prod = _mm256_mullo_epi32(va, vb);
        acc = _mm256_add_epi32(acc, prod);
    }

    // Horizontal sum reduction
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum128 = _mm_hadd_epi32(sum128, sum128);
    let sum128 = _mm_hadd_epi32(sum128, sum128);
    let mut result = _mm_cvtsi128_si32(sum128);

    // Handle remainder
    for i in (chunks * 8)..len {
        result = result.wrapping_add((*a_ptr.add(i)).wrapping_mul(*b_ptr.add(i)));
    }

    result
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_gemv_i32(
    x: &[i32],
    weights: &[i32],
    out: &mut [i32],
    in_features: usize,
    out_features: usize,
) {
    let x_ptr = x.as_ptr();
    let w_ptr = weights.as_ptr();

    for j in 0..out_features {
        let mut acc = _mm256_setzero_si256();
        let chunks = in_features / 8;

        for k_chunk in 0..chunks {
            let k = k_chunk * 8;

            let vx = _mm256_loadu_si256(x_ptr.add(k) as *const __m256i);

            let indices = _mm256_setr_epi32(
                (k * out_features + j) as i32,
                ((k + 1) * out_features + j) as i32,
                ((k + 2) * out_features + j) as i32,
                ((k + 3) * out_features + j) as i32,
                ((k + 4) * out_features + j) as i32,
                ((k + 5) * out_features + j) as i32,
                ((k + 6) * out_features + j) as i32,
                ((k + 7) * out_features + j) as i32,
            );

            let vw = _mm256_i32gather_epi32::<4>(w_ptr, indices);
            let prod = _mm256_mullo_epi32(vx, vw);
            acc = _mm256_add_epi32(acc, prod);
        }

        // Horizontal sum
        let hi = _mm256_extracti128_si256(acc, 1);
        let lo = _mm256_castsi256_si128(acc);
        let sum128 = _mm_add_epi32(lo, hi);
        let sum128 = _mm_hadd_epi32(sum128, sum128);
        let sum128 = _mm_hadd_epi32(sum128, sum128);
        let mut result = _mm_cvtsi128_si32(sum128);

        // Remainder
        for k in (chunks * 8)..in_features {
            result = result.wrapping_add(x[k].wrapping_mul(weights[k * out_features + j]));
        }

        out[j] = result;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_quantize_f32_to_i32(x: &[f32], out: &mut [i32], scale: f32, qmax: i32) {
    let inv_scale = _mm256_set1_ps(1.0 / scale);
    let qmax_f = _mm256_set1_ps(qmax as f32);
    let neg_qmax_f = _mm256_set1_ps(-qmax as f32);

    let len = x.len();
    let chunks = len / 8;

    for i in 0..chunks {
        let v = _mm256_loadu_ps(x.as_ptr().add(i * 8));
        let scaled = _mm256_mul_ps(v, inv_scale);
        let rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let clamped = _mm256_min_ps(_mm256_max_ps(rounded, neg_qmax_f), qmax_f);
        let int_val = _mm256_cvtps_epi32(clamped);
        _mm256_storeu_si256(out.as_mut_ptr().add(i * 8) as *mut __m256i, int_val);
    }

    // Remainder
    let inv_scale_scalar = 1.0 / scale;
    let qmax_f_scalar = qmax as f32;
    for i in (chunks * 8)..len {
        let scaled = x[i] * inv_scale_scalar;
        let rounded = scaled.round();
        let clamped = rounded.clamp(-qmax_f_scalar, qmax_f_scalar);
        out[i] = clamped as i32;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dequantize_i32_to_f32(q: &[i32], out: &mut [f32], scale: f32) {
    let scale_vec = _mm256_set1_ps(scale);
    let len = q.len();
    let chunks = len / 8;

    for i in 0..chunks {
        let int_val = _mm256_loadu_si256(q.as_ptr().add(i * 8) as *const __m256i);
        let float_val = _mm256_cvtepi32_ps(int_val);
        let scaled = _mm256_mul_ps(float_val, scale_vec);
        _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), scaled);
    }

    // Remainder
    for i in (chunks * 8)..len {
        out[i] = (q[i] as f32) * scale;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_div_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
    // Optimized path when stride == 1 and enough scales
    if stride == 1 && scales.len() >= 8 {
        let len = x.len().min(scales.len());
        let chunks = len / 8;

        for i in 0..chunks {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i * 8));
            let vs = _mm256_loadu_ps(scales.as_ptr().add(i * 8));
            let result = _mm256_div_ps(vx, vs);
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), result);
        }

        // Remainder
        for i in (chunks * 8)..x.len() {
            let scale_idx = i % scales.len();
            out[i] = x[i] / scales[scale_idx];
        }
    } else {
        // Fall back to scalar for complex broadcast patterns
        ScalarKernels::div_broadcast_f32(x, scales, out, stride);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_mul_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
    // Optimized path when stride == 1 and enough scales
    if stride == 1 && scales.len() >= 8 {
        let len = x.len().min(scales.len());
        let chunks = len / 8;

        for i in 0..chunks {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i * 8));
            let vs = _mm256_loadu_ps(scales.as_ptr().add(i * 8));
            let result = _mm256_mul_ps(vx, vs);
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), result);
        }

        // Remainder
        for i in (chunks * 8)..x.len() {
            let scale_idx = i % scales.len();
            out[i] = x[i] * scales[scale_idx];
        }
    } else {
        // Fall back to scalar for complex broadcast patterns
        ScalarKernels::mul_broadcast_f32(x, scales, out, stride);
    }
}

// ============================================================================
// Trait implementations (safe wrappers)
// ============================================================================

impl MaxAbsReduce for Avx2Kernels {
    /// Find maximum absolute value using AVX2 256-bit operations
    ///
    /// # Safety
    ///
    /// This function is safe to call, but callers should verify AVX2 support
    /// via `detect_simd_level()` before using for correctness.
    fn max_abs_f32(data: &[f32]) -> f32 {
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_max_abs_f32(data) }
    }
}

impl DotProductI32 for Avx2Kernels {
    fn dot_i32(a: &[i32], b: &[i32]) -> i32 {
        debug_assert_eq!(a.len(), b.len(), "Dot product requires equal lengths");
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_dot_i32(a, b) }
    }

    fn dot_i32_to_i64(a: &[i32], b: &[i32]) -> i64 {
        // AVX2 doesn't have efficient i32→i64 widening multiply
        // Use scalar implementation for correctness
        ScalarKernels::dot_i32_to_i64(a, b)
    }
}

impl GemmI32 for Avx2Kernels {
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

        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_gemv_i32(x, weights, out, in_features, out_features) }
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

impl QuantizeKernel for Avx2Kernels {
    fn quantize_f32_to_i32(x: &[f32], out: &mut [i32], scale: f32, qmax: i32) {
        debug_assert_eq!(x.len(), out.len());
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_quantize_f32_to_i32(x, out, scale, qmax) }
    }

    fn dequantize_i32_to_f32(q: &[i32], out: &mut [f32], scale: f32) {
        debug_assert_eq!(q.len(), out.len());
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_dequantize_i32_to_f32(q, out, scale) }
    }
}

impl ScaleKernel for Avx2Kernels {
    fn div_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        debug_assert_eq!(x.len(), out.len());
        debug_assert!(!scales.is_empty());
        debug_assert!(stride > 0);
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_div_broadcast_f32(x, scales, out, stride) }
    }

    fn mul_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize) {
        debug_assert_eq!(x.len(), out.len());
        debug_assert!(!scales.is_empty());
        debug_assert!(stride > 0);
        // Safety: Caller must ensure AVX2 is available
        unsafe { avx2_mul_broadcast_f32(x, scales, out, stride) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::detect::detect_simd_level;

    fn has_avx2() -> bool {
        detect_simd_level().has_avx2()
    }

    #[test]
    fn test_avx2_max_abs_matches_scalar() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        // Test various sizes including non-aligned
        for size in [0, 1, 7, 8, 9, 15, 16, 17, 100, 127, 128, 129] {
            let data: Vec<f32> = (0..size).map(|i| (i as f32) * 0.1 - 5.0).collect();

            let scalar_result = ScalarKernels::max_abs_f32(&data);
            let avx2_result = Avx2Kernels::max_abs_f32(&data);

            assert!(
                (scalar_result - avx2_result).abs() < 1e-6,
                "Mismatch for size {}: scalar={}, avx2={}",
                size,
                scalar_result,
                avx2_result
            );
        }
    }

    #[test]
    fn test_avx2_dot_i32_matches_scalar() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        for size in [0, 1, 7, 8, 9, 15, 16, 17, 64, 127, 128, 129] {
            let a: Vec<i32> = (0..size).map(|i| (i as i32) - (size as i32 / 2)).collect();
            let b: Vec<i32> = (0..size).map(|i| ((i * 3) as i32) % 100 - 50).collect();

            let scalar_result = ScalarKernels::dot_i32(&a, &b);
            let avx2_result = Avx2Kernels::dot_i32(&a, &b);

            assert_eq!(
                scalar_result, avx2_result,
                "Mismatch for size {}: scalar={}, avx2={}",
                size, scalar_result, avx2_result
            );
        }
    }

    #[test]
    fn test_avx2_gemv_matches_scalar() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        let in_features = 64;
        let out_features = 32;

        let x: Vec<i32> = (0..in_features).map(|i| (i % 127) as i32 - 63).collect();
        let weights: Vec<i32> = (0..in_features * out_features)
            .map(|i| ((i * 7) % 127) as i32 - 63)
            .collect();

        let mut scalar_out = vec![0i32; out_features];
        let mut avx2_out = vec![0i32; out_features];

        ScalarKernels::gemv_i32(&x, &weights, &mut scalar_out, in_features, out_features);
        Avx2Kernels::gemv_i32(&x, &weights, &mut avx2_out, in_features, out_features);

        assert_eq!(scalar_out, avx2_out, "GEMV results must match exactly");
    }

    #[test]
    fn test_avx2_quantize_matches_scalar() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        for size in [1, 7, 8, 9, 16, 100] {
            let x: Vec<f32> = (0..size).map(|i| (i as f32) * 0.02 - 0.5).collect();
            let scale = 0.01;
            let qmax = 127;

            let mut scalar_out = vec![0i32; size];
            let mut avx2_out = vec![0i32; size];

            ScalarKernels::quantize_f32_to_i32(&x, &mut scalar_out, scale, qmax);
            Avx2Kernels::quantize_f32_to_i32(&x, &mut avx2_out, scale, qmax);

            assert_eq!(
                scalar_out, avx2_out,
                "Quantization mismatch for size {}",
                size
            );
        }
    }

    #[test]
    fn test_avx2_dequantize_matches_scalar() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        for size in [1, 7, 8, 9, 16, 100] {
            let q: Vec<i32> = (0..size).map(|i| (i as i32) - (size as i32 / 2)).collect();
            let scale = 0.01;

            let mut scalar_out = vec![0.0f32; size];
            let mut avx2_out = vec![0.0f32; size];

            ScalarKernels::dequantize_i32_to_f32(&q, &mut scalar_out, scale);
            Avx2Kernels::dequantize_i32_to_f32(&q, &mut avx2_out, scale);

            for (s, a) in scalar_out.iter().zip(avx2_out.iter()) {
                assert!(
                    (s - a).abs() < 1e-6,
                    "Dequantization mismatch: scalar={}, avx2={}",
                    s,
                    a
                );
            }
        }
    }

    #[test]
    fn test_avx2_determinism() {
        if !has_avx2() {
            println!("Skipping AVX2 test: AVX2 not available");
            return;
        }

        let data: Vec<f32> = (0..100).map(|i| (i as f32) * 0.01 - 0.5).collect();

        let r1 = Avx2Kernels::max_abs_f32(&data);
        let r2 = Avx2Kernels::max_abs_f32(&data);
        assert_eq!(r1.to_bits(), r2.to_bits(), "Results must be bit-identical");
    }
}
