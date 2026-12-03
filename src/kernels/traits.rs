//! Kernel Trait Definitions
//!
//! Defines the interface for all kernel operations per SDS-KRN specification.
//! All implementations must satisfy:
//!
//! - SDS-KRN §11.1: Exact decomposition
//! - SDS-KRN §11.4: Determinism (identical inputs → identical outputs)

/// Maximum absolute value reduction
///
/// Computes: max(|x[0]|, |x[1]|, ..., |x[n-1]|)
///
/// Used in quantization for computing scale factors.
pub trait MaxAbsReduce {
    /// Find maximum absolute value in slice
    ///
    /// Returns 0.0 for empty slices.
    fn max_abs_f32(data: &[f32]) -> f32;

    /// Find maximum absolute value with epsilon floor
    ///
    /// Returns max_abs + eps to prevent division by zero in scaling.
    #[inline]
    fn max_abs_f32_eps(data: &[f32], eps: f32) -> f32 {
        Self::max_abs_f32(data) + eps
    }
}

/// Integer dot product with 32-bit accumulation
///
/// Per SDS-KRN §8-9: accumulation MUST use ≥32 bits to prevent overflow.
///
/// For 8-bit quantized values in [-127, 127], the maximum dot product
/// magnitude for dimension d is: 127² × d = 16,129 × d
///
/// Safe for d ≤ 133,169 with i32 accumulation.
pub trait DotProductI32 {
    /// Compute dot product of two i32 slices
    ///
    /// Returns: sum(a[i] * b[i]) for all i
    ///
    /// # Panics
    ///
    /// Debug builds panic if slice lengths differ.
    fn dot_i32(a: &[i32], b: &[i32]) -> i32;

    /// Compute dot product accumulating to i64 for overflow safety
    ///
    /// Use when d_head > 8192 or values may exceed 8-bit range.
    fn dot_i32_to_i64(a: &[i32], b: &[i32]) -> i64;
}

/// Matrix-vector and matrix-matrix multiply with 32-bit integer accumulation
///
/// Per SDS-KRN §8: C = A^(q) × B^(q) must be exact over quantized operands.
///
/// Weight layout: row-major, shape [in_features, out_features]
/// - weights[k, j] = weights[k * out_features + j]
pub trait GemmI32 {
    /// Matrix-vector multiply: out = x @ W
    ///
    /// - x: [in_features]
    /// - weights: [in_features × out_features], row-major
    /// - out: [out_features]
    ///
    /// Each output element: out[j] = sum_k(x[k] * weights[k, j])
    fn gemv_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        in_features: usize,
        out_features: usize,
    );

    /// Batched matrix multiply: out = X @ W
    ///
    /// - x: [batch × in_features], row-major
    /// - weights: [in_features × out_features], row-major
    /// - out: [batch × out_features], row-major
    fn gemm_i32(
        x: &[i32],
        weights: &[i32],
        out: &mut [i32],
        batch: usize,
        in_features: usize,
        out_features: usize,
    );
}

/// Quantization and dequantization kernels
///
/// Implements SDS-QNT uniform symmetric quantization:
/// - Quantize: q[i] = clamp(round(x[i] / scale), -qmax, qmax)
/// - Dequantize: x[i] = q[i] × scale
pub trait QuantizeKernel {
    /// Quantize f32 values to i32 with scale and clipping
    ///
    /// Formula: out[i] = clamp(round(x[i] / scale), -qmax, qmax)
    fn quantize_f32_to_i32(x: &[f32], out: &mut [i32], scale: f32, qmax: i32);

    /// Dequantize i32 values to f32
    ///
    /// Formula: out[i] = q[i] × scale
    fn dequantize_i32_to_f32(q: &[i32], out: &mut [f32], scale: f32);
}

/// Element-wise scaling operations with broadcasting
pub trait ScaleKernel {
    /// Divide with broadcast: out[i] = x[i] / scales[index(i)]
    ///
    /// The scale index is computed as: (i / stride) % scales.len()
    fn div_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize);

    /// Multiply with broadcast: out[i] = x[i] × scales[index(i)]
    ///
    /// The scale index is computed as: (i / stride) % scales.len()
    fn mul_broadcast_f32(x: &[f32], scales: &[f32], out: &mut [f32], stride: usize);
}

#[cfg(test)]
mod tests {
    use super::*;

    // Trait bounds test - ensures traits are object-safe where needed
    fn _test_trait_bounds<T: MaxAbsReduce + DotProductI32 + GemmI32 + QuantizeKernel>() {}
}
