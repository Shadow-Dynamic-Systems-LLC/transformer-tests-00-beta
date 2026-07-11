//! Ternary quantization for transformer weights
//!
//! Implements ternary quantization per SDS-QNT §8.1-8.2 and bitplane encoding per SDS-ADD §5.1.
//!
//! # Ternary Domain
//!
//! Ternary values: t ∈ {-1, 0, +1}
//!
//! # Bitplane Encoding (SDS-ADD §5.1.1)
//!
//! - mask bit: m = 1 if t ≠ 0, else 0
//! - sign bit: s = 1 if t = +1, else 0 (only valid where mask=1)
//! - Reconstruction: t = m · (2s - 1)
//!
//! # Quantization Methods
//!
//! - **Ternary-A** (SDS-QNT §8.1): Δ = mean(|W|), then clip(round(W/Δ), -1, 1)
//! - **Ternary-B** (SDS-QNT §8.2): Thresholded - values within ±Δt map to 0

use bitvec::prelude::*;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

/// Ternary value domain: {-1, 0, +1}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Ternary {
    Neg = -1,
    Zero = 0,
    Pos = 1,
}

impl Ternary {
    /// Convert from i8
    pub fn from_i8(v: i8) -> Self {
        match v {
            -1 => Ternary::Neg,
            0 => Ternary::Zero,
            1 => Ternary::Pos,
            _ => panic!("Invalid ternary value: {}", v),
        }
    }

    /// Convert to i8
    pub fn to_i8(self) -> i8 {
        self as i8
    }

    /// Convert to i32 for accumulation
    pub fn to_i32(self) -> i32 {
        self as i32
    }
}

/// Ternary tensor with bitplane encoding
///
/// Per SDS-ADD §5.1.1:
/// - mask[i] = 1 if value[i] ≠ 0
/// - sign[i] = 1 if value[i] = +1 (only meaningful where mask=1)
/// - Reconstruction: t = mask · (2·sign - 1)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TernaryTensor {
    /// Non-zero indicator bits
    mask: BitVec<u8, Lsb0>,
    /// Sign bits (1 = positive, 0 = negative; only valid where mask=1)
    sign: BitVec<u8, Lsb0>,
    /// Scale factor Δ for dequantization: w_fp = t · scale
    scale: f32,
    /// Tensor shape (rows, cols)
    shape: (usize, usize),
}

impl TernaryTensor {
    /// Create from raw components
    pub fn new(
        mask: BitVec<u8, Lsb0>,
        sign: BitVec<u8, Lsb0>,
        scale: f32,
        shape: (usize, usize),
    ) -> Self {
        let total = shape.0 * shape.1;
        assert_eq!(mask.len(), total, "Mask length mismatch");
        assert_eq!(sign.len(), total, "Sign length mismatch");
        Self { mask, sign, scale, shape }
    }

    /// Get shape
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Get number of rows
    pub fn nrows(&self) -> usize {
        self.shape.0
    }

    /// Get number of columns
    pub fn ncols(&self) -> usize {
        self.shape.1
    }

    /// Get scale factor
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Get total number of elements
    pub fn len(&self) -> usize {
        self.shape.0 * self.shape.1
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get ternary value at (row, col)
    ///
    /// Reconstruction per SDS-ADD §5.1.1: t = m · (2s - 1)
    pub fn get(&self, row: usize, col: usize) -> Ternary {
        let idx = row * self.shape.1 + col;
        self.get_linear(idx)
    }

    /// Get ternary value at linear index
    pub fn get_linear(&self, idx: usize) -> Ternary {
        let m = self.mask[idx];
        if !m {
            Ternary::Zero
        } else {
            let s = self.sign[idx];
            if s { Ternary::Pos } else { Ternary::Neg }
        }
    }

    /// Get raw mask bits for a row (for SIMD kernels)
    ///
    /// Rows are packed contiguously and need not start on a byte boundary.
    /// Returns the covering byte slice plus the bit offset of the row's
    /// first element within the first byte; callers MUST add this offset
    /// when indexing bits (bit j of the row lives at slice bit `offset + j`).
    pub fn row_mask_bytes(&self, row: usize) -> (&[u8], usize) {
        let start_bit = row * self.shape.1;
        let end_bit = start_bit + self.shape.1;
        let start_byte = start_bit / 8;
        let end_byte = end_bit.div_ceil(8);
        (&self.mask.as_raw_slice()[start_byte..end_byte], start_bit % 8)
    }

    /// Get raw sign bits for a row (for SIMD kernels)
    ///
    /// Same offset contract as [`Self::row_mask_bytes`].
    pub fn row_sign_bytes(&self, row: usize) -> (&[u8], usize) {
        let start_bit = row * self.shape.1;
        let end_bit = start_bit + self.shape.1;
        let start_byte = start_bit / 8;
        let end_byte = end_bit.div_ceil(8);
        (&self.sign.as_raw_slice()[start_byte..end_byte], start_bit % 8)
    }

    /// Dequantize to FP32: w = t · scale
    pub fn dequantize(&self) -> Array2<f32> {
        let mut result = Array2::zeros(self.shape);
        for i in 0..self.shape.0 {
            for j in 0..self.shape.1 {
                let t = self.get(i, j);
                result[[i, j]] = t.to_i32() as f32 * self.scale;
            }
        }
        result
    }

    /// Count non-zero elements (sparsity metric)
    pub fn count_nonzero(&self) -> usize {
        self.mask.count_ones()
    }

    /// Compute sparsity ratio (fraction of zeros)
    pub fn sparsity(&self) -> f32 {
        1.0 - (self.count_nonzero() as f32 / self.len() as f32)
    }

    /// Memory usage in bytes (2 bits per weight + metadata)
    pub fn memory_bytes(&self) -> usize {
        // mask + sign bitvecs, each rounded up to byte boundary
        let bits_per_vec = self.len();
        let bytes_per_vec = bits_per_vec.div_ceil(8);
        bytes_per_vec * 2 + std::mem::size_of::<f32>() + std::mem::size_of::<(usize, usize)>()
    }

    /// Transpose the tensor (swap rows and cols)
    ///
    /// Creates a new TernaryTensor with shape (cols, rows) where
    /// result[j, i] = self[i, j].
    ///
    /// This is needed for efficient GEMV: y = W @ x becomes y = W^T @ x
    /// when weights are stored as [in_features, out_features].
    pub fn transpose(&self) -> TernaryTensor {
        let (rows, cols) = self.shape;
        let total = rows * cols;

        let mut new_mask = BitVec::<u8, Lsb0>::with_capacity(total);
        let mut new_sign = BitVec::<u8, Lsb0>::with_capacity(total);

        // Transpose: new[j * rows + i] = old[i * cols + j]
        for j in 0..cols {
            for i in 0..rows {
                let old_idx = i * cols + j;
                new_mask.push(self.mask[old_idx]);
                new_sign.push(self.sign[old_idx]);
            }
        }

        TernaryTensor::new(new_mask, new_sign, self.scale, (cols, rows))
    }
}

/// Ternary-A quantization (SDS-QNT §8.1)
///
/// Algorithm:
/// 1. Compute Δ = mean(|W|)
/// 2. Quantize: t_i = clip(round(W_i / Δ), -1, 1)
/// 3. Reconstruction: W_hat = t · Δ
///
/// # Arguments
/// * `weights` - FP32 weight matrix [rows, cols]
///
/// # Returns
/// TernaryTensor with bitplane encoding and scale factor Δ
pub fn ternary_a_quantize(weights: &Array2<f32>) -> TernaryTensor {
    let total = weights.len();
    if total == 0 {
        return TernaryTensor::new(
            BitVec::new(),
            BitVec::new(),
            0.0,
            weights.dim(),
        );
    }

    // Δ = mean(|W|) per SDS-QNT §8.1
    let delta: f32 = weights.iter().map(|&w| w.abs()).sum::<f32>() / total as f32;

    // Handle zero delta (all-zero weights)
    if delta < f32::EPSILON {
        return TernaryTensor::new(
            bitvec![u8, Lsb0; 0; total],
            bitvec![u8, Lsb0; 0; total],
            0.0,
            weights.dim(),
        );
    }

    // Quantize to ternary
    let mut mask = BitVec::<u8, Lsb0>::with_capacity(total);
    let mut sign = BitVec::<u8, Lsb0>::with_capacity(total);

    for &w in weights.iter() {
        let scaled = w / delta;
        let t = scaled.round().clamp(-1.0, 1.0) as i8;

        match t {
            0 => {
                mask.push(false);
                sign.push(false); // Don't care, but need placeholder
            }
            1 => {
                mask.push(true);
                sign.push(true);
            }
            -1 => {
                mask.push(true);
                sign.push(false);
            }
            _ => unreachable!(),
        }
    }

    TernaryTensor::new(mask, sign, delta, weights.dim())
}

/// Ternary-B quantization with thresholding (SDS-QNT §8.2)
///
/// Algorithm:
/// 1. Compute threshold Δt = c · E[|W|] where c is threshold coefficient
/// 2. Quantize:
///    - t = +1 if W > Δt
///    - t = 0  if |W| ≤ Δt
///    - t = -1 if W < -Δt
/// 3. Scale factors:
///    - Δ+ = mean(W where W > Δt)
///    - Δ- = mean(|W| where W < -Δt)
///    - Use Δ = (Δ+ + Δ-) / 2 for simplicity
///
/// # Arguments
/// * `weights` - FP32 weight matrix [rows, cols]
/// * `threshold_coef` - Coefficient c for threshold (typically 0.7)
///
/// # Returns
/// TernaryTensor with increased sparsity
pub fn ternary_b_quantize(weights: &Array2<f32>, threshold_coef: f32) -> TernaryTensor {
    let total = weights.len();
    if total == 0 {
        return TernaryTensor::new(
            BitVec::new(),
            BitVec::new(),
            0.0,
            weights.dim(),
        );
    }

    // E[|W|]
    let mean_abs: f32 = weights.iter().map(|&w| w.abs()).sum::<f32>() / total as f32;

    // Handle zero mean (all-zero weights)
    if mean_abs < f32::EPSILON {
        return TernaryTensor::new(
            bitvec![u8, Lsb0; 0; total],
            bitvec![u8, Lsb0; 0; total],
            0.0,
            weights.dim(),
        );
    }

    // Δt = c · E[|W|]
    let threshold = threshold_coef * mean_abs;

    // Compute scale factors from values above threshold
    let mut sum_pos = 0.0f32;
    let mut count_pos = 0usize;
    let mut sum_neg = 0.0f32;
    let mut count_neg = 0usize;

    for &w in weights.iter() {
        if w > threshold {
            sum_pos += w;
            count_pos += 1;
        } else if w < -threshold {
            sum_neg += w.abs();
            count_neg += 1;
        }
    }

    // Scale factor: average of positive and negative magnitudes
    let delta_pos = if count_pos > 0 { sum_pos / count_pos as f32 } else { mean_abs };
    let delta_neg = if count_neg > 0 { sum_neg / count_neg as f32 } else { mean_abs };
    let delta = (delta_pos + delta_neg) / 2.0;

    // Quantize to ternary with thresholding
    let mut mask = BitVec::<u8, Lsb0>::with_capacity(total);
    let mut sign = BitVec::<u8, Lsb0>::with_capacity(total);

    for &w in weights.iter() {
        if w > threshold {
            mask.push(true);
            sign.push(true);
        } else if w < -threshold {
            mask.push(true);
            sign.push(false);
        } else {
            mask.push(false);
            sign.push(false); // Placeholder
        }
    }

    TernaryTensor::new(mask, sign, delta, weights.dim())
}

/// Compute quantization error metrics
#[derive(Debug, Clone)]
pub struct TernaryQuantizationMetrics {
    /// Mean squared error
    pub mse: f32,
    /// Maximum absolute error
    pub max_error: f32,
    /// Sparsity (fraction of zeros)
    pub sparsity: f32,
    /// Compression ratio (FP32 bytes / ternary bytes)
    pub compression_ratio: f32,
}

/// Compute metrics for ternary quantization
pub fn compute_ternary_metrics(
    original: &Array2<f32>,
    quantized: &TernaryTensor,
) -> TernaryQuantizationMetrics {
    let reconstructed = quantized.dequantize();
    let diff = original - &reconstructed;

    let mse = diff.iter().map(|&x| x * x).sum::<f32>() / diff.len() as f32;
    let max_error = diff.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
    let sparsity = quantized.sparsity();

    // FP32: 4 bytes per weight
    // Ternary: 2 bits per weight = 0.25 bytes
    let fp32_bytes = original.len() * 4;
    let ternary_bytes = quantized.memory_bytes();
    let compression_ratio = fp32_bytes as f32 / ternary_bytes as f32;

    TernaryQuantizationMetrics {
        mse,
        max_error,
        sparsity,
        compression_ratio,
    }
}

/// Per-channel ternary quantization for vector alpha support
///
/// Applies ternary quantization independently per output channel,
/// allowing different scale factors per channel.
pub fn ternary_a_quantize_per_channel(weights: &Array2<f32>) -> (TernaryTensor, Array1<f32>) {
    let (rows, cols) = weights.dim();
    let total = rows * cols;

    if total == 0 {
        return (
            TernaryTensor::new(BitVec::new(), BitVec::new(), 1.0, (rows, cols)),
            Array1::zeros(cols),
        );
    }

    // Compute per-channel delta (mean abs per column)
    let mut deltas = Array1::zeros(cols);
    for j in 0..cols {
        let col_sum: f32 = weights.column(j).iter().map(|&w| w.abs()).sum();
        deltas[j] = col_sum / rows as f32;
        if deltas[j] < f32::EPSILON {
            deltas[j] = 1.0; // Prevent division by zero
        }
    }

    // Quantize with per-channel scales
    let mut mask = BitVec::<u8, Lsb0>::with_capacity(total);
    let mut sign = BitVec::<u8, Lsb0>::with_capacity(total);

    for i in 0..rows {
        for j in 0..cols {
            let w = weights[[i, j]];
            let scaled = w / deltas[j];
            let t = scaled.round().clamp(-1.0, 1.0) as i8;

            match t {
                0 => {
                    mask.push(false);
                    sign.push(false);
                }
                1 => {
                    mask.push(true);
                    sign.push(true);
                }
                -1 => {
                    mask.push(true);
                    sign.push(false);
                }
                _ => unreachable!(),
            }
        }
    }

    // Use mean delta as the tensor's scale (per-channel scales stored separately)
    let mean_delta = deltas.mean().unwrap_or(1.0);
    let tensor = TernaryTensor::new(mask, sign, mean_delta, (rows, cols));

    (tensor, deltas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_ternary_enum() {
        assert_eq!(Ternary::Neg.to_i8(), -1);
        assert_eq!(Ternary::Zero.to_i8(), 0);
        assert_eq!(Ternary::Pos.to_i8(), 1);

        assert_eq!(Ternary::from_i8(-1), Ternary::Neg);
        assert_eq!(Ternary::from_i8(0), Ternary::Zero);
        assert_eq!(Ternary::from_i8(1), Ternary::Pos);
    }

    #[test]
    fn test_ternary_a_basic() {
        // Simple test: values that clearly map to -1, 0, +1
        let weights = array![
            [1.0, 0.0, -1.0],
            [0.5, -0.5, 0.0],
        ];

        let quantized = ternary_a_quantize(&weights);

        assert_eq!(quantized.shape(), (2, 3));
        assert!(quantized.scale() > 0.0);

        // Check reconstruction is reasonable
        let reconstructed = quantized.dequantize();
        assert_eq!(reconstructed.shape(), weights.shape());
    }

    #[test]
    fn test_ternary_a_bitplane_encoding() {
        // Test bitplane encoding: t = m · (2s - 1)
        let weights = array![
            [1.0, -1.0],
            [0.0, 1.0],
        ];

        let quantized = ternary_a_quantize(&weights);

        // Verify reconstruction formula
        assert_eq!(quantized.get(0, 0), Ternary::Pos);  // 1.0 -> +1
        assert_eq!(quantized.get(0, 1), Ternary::Neg);  // -1.0 -> -1
        assert_eq!(quantized.get(1, 0), Ternary::Zero); // 0.0 -> 0
        assert_eq!(quantized.get(1, 1), Ternary::Pos);  // 1.0 -> +1
    }

    #[test]
    fn test_ternary_b_thresholding() {
        // Values near zero should become 0 with thresholding
        let weights = array![
            [1.0, 0.1, -1.0],
            [0.05, -0.1, 0.9],
        ];

        let quantized = ternary_b_quantize(&weights, 0.5);

        // High threshold should zero out small values
        assert!(quantized.sparsity() > 0.0);

        // Large values should still be quantized
        assert_ne!(quantized.get(0, 0), Ternary::Zero); // 1.0 should stay
        assert_ne!(quantized.get(0, 2), Ternary::Zero); // -1.0 should stay
    }

    #[test]
    fn test_sparsity_increases_with_threshold() {
        let weights = Array2::from_shape_fn((100, 100), |(i, j)| {
            ((i + j) as f32 * 0.01).sin()
        });

        let q_b_low = ternary_b_quantize(&weights, 0.3);
        let q_b_mid = ternary_b_quantize(&weights, 0.5);
        let q_b_high = ternary_b_quantize(&weights, 0.7);

        // Higher threshold coefficient = more zeros = higher sparsity
        assert!(
            q_b_mid.sparsity() >= q_b_low.sparsity(),
            "mid sparsity {} should be >= low sparsity {}",
            q_b_mid.sparsity(), q_b_low.sparsity()
        );
        assert!(
            q_b_high.sparsity() >= q_b_mid.sparsity(),
            "high sparsity {} should be >= mid sparsity {}",
            q_b_high.sparsity(), q_b_mid.sparsity()
        );
    }

    #[test]
    fn test_compression_ratio() {
        let weights = Array2::from_shape_fn((256, 256), |(i, j)| {
            ((i * j) as f32 * 0.001).sin()
        });

        let quantized = ternary_a_quantize(&weights);
        let metrics = compute_ternary_metrics(&weights, &quantized);

        // Should achieve significant compression
        // FP32: 4 bytes, Ternary: ~0.25 bytes -> ~16x compression
        assert!(metrics.compression_ratio > 10.0);
    }

    #[test]
    fn test_zero_weights() {
        let weights = Array2::zeros((10, 10));
        let quantized = ternary_a_quantize(&weights);

        assert_eq!(quantized.sparsity(), 1.0); // All zeros
        assert_eq!(quantized.count_nonzero(), 0);
    }

    #[test]
    fn test_dequantize_roundtrip() {
        let weights = array![
            [1.0, 0.0, -1.0],
            [-1.0, 1.0, 0.0],
        ];

        let quantized = ternary_a_quantize(&weights);
        let reconstructed = quantized.dequantize();

        // Verify reconstruction has correct shape
        assert_eq!(reconstructed.shape(), weights.shape());

        // For clean ternary inputs, reconstruction should be close
        let metrics = compute_ternary_metrics(&weights, &quantized);
        assert!(metrics.mse < 0.1);
    }

    #[test]
    fn test_per_channel_quantization() {
        // Different scales per channel
        let weights = array![
            [10.0, 1.0, 0.1],
            [20.0, 2.0, 0.2],
            [-10.0, -1.0, -0.1],
        ];

        let (quantized, deltas) = ternary_a_quantize_per_channel(&weights);

        assert_eq!(quantized.shape(), (3, 3));
        assert_eq!(deltas.len(), 3);
        // First column has larger values -> larger delta
        assert!(deltas[0] > deltas[1]);
        assert!(deltas[1] > deltas[2]);
    }

    #[test]
    fn test_memory_efficiency() {
        let weights = Array2::from_shape_fn((1024, 768), |(i, j)| {
            ((i + j) as f32 * 0.001).sin()
        });

        let quantized = ternary_a_quantize(&weights);

        // FP32: 1024 * 768 * 4 = 3,145,728 bytes
        // Ternary: 1024 * 768 * 2 / 8 = ~196,608 bytes (plus overhead)
        let fp32_bytes = 1024 * 768 * 4;
        let ternary_bytes = quantized.memory_bytes();

        assert!(ternary_bytes < fp32_bytes / 10); // At least 10x compression
    }

    #[test]
    fn test_row_byte_access() {
        let weights = array![
            [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0], // 8 elements = 1 byte
            [-1.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0],
        ];

        let quantized = ternary_a_quantize(&weights);

        // Should be able to access raw bytes for SIMD
        let (mask_bytes, mask_offset) = quantized.row_mask_bytes(0);
        let (sign_bytes, sign_offset) = quantized.row_sign_bytes(0);

        assert!(!mask_bytes.is_empty());
        assert!(!sign_bytes.is_empty());
        assert_eq!(mask_offset, 0);
        assert_eq!(sign_offset, 0);

        // Row 1 of an 8-wide tensor starts on a byte boundary too
        let (_, offset_row1) = quantized.row_mask_bytes(1);
        assert_eq!(offset_row1, 0);
    }

    #[test]
    fn test_row_byte_access_unaligned() {
        // 3 columns: rows do NOT start on byte boundaries (row 1 starts at bit 3)
        let weights = array![
            [1.0, -1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, 1.0, -1.0],
        ];

        let quantized = ternary_a_quantize(&weights);

        let (_, offset_row1) = quantized.row_mask_bytes(1);
        assert_eq!(offset_row1, 3);
        let (_, offset_row2) = quantized.row_mask_bytes(2);
        assert_eq!(offset_row2, 6);
    }

    #[test]
    fn test_transpose() {
        let weights = array![
            [1.0, -1.0, 0.0],
            [-1.0, 0.0, 1.0],
        ];

        let quantized = ternary_a_quantize(&weights);
        let transposed = quantized.transpose();

        // Shape should be swapped
        assert_eq!(quantized.shape(), (2, 3));
        assert_eq!(transposed.shape(), (3, 2));

        // Values should be transposed
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(
                    quantized.get(i, j),
                    transposed.get(j, i),
                    "Mismatch at ({}, {})",
                    i, j
                );
            }
        }
    }
}
