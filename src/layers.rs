//! Neural network layers with quantization support
//!
//! Implements quantized linear transformations using vector alpha scaling
//! discovered through calibration experiments.
//!
//! # Layer Types
//!
//! - `QuantizedLinear`: 8-bit INT8 weights and activations
//! - `TernaryLinear`: Ternary {-1, 0, +1} weights, INT8 activations
//!
//! # Mixed Precision (per SDS-ADD §5.2)
//!
//! TernaryLinear uses:
//! - Weights: Ternary (2 bits/weight via bitplane encoding)
//! - Activations: INT8 (dynamic quantization)
//! - Accumulation: INT32 (safe for d ≤ 16M)
//! - Boundaries: FP32 (scales, norms)

use ndarray::{Array1, Array2};
use crate::calibration::ProjectionCalibration;
use crate::quantization::uniform_symmetric_quantize;
use crate::kernels::Dispatch;
use crate::kernels::ternary::TernaryDispatch;
use crate::ternary::{TernaryTensor, ternary_a_quantize, ternary_b_quantize};
use crate::norms::{gelu_array, silu_array};

/// Quantized linear layer with per-channel vector alpha
///
/// Implements Y = XW with quantized weights and activations using
/// SQ-Unified scaling: s_j = (A / B_j)^α_j per output channel.
///
/// # Architecture
/// - Weights: [in_features, out_features]
/// - Alpha: [out_features] - per-channel scaling exponent
/// - Quantization: 8-bit uniform symmetric
/// - Scaling: SQ-Unified (robust to α choice)
///
/// # Example
/// ```no_run
/// use sds_quantization::layers::QuantizedLinear;
/// use ndarray::Array2;
///
/// let weights = Array2::zeros((768, 3072)); // GPT-2 FFN up-projection
/// let layer = QuantizedLinear::new(weights, None, 8);
///
/// let input = Array2::zeros((128, 768)); // [batch, in_features]
/// let output = layer.forward(&input);     // [batch, out_features]
/// ```
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    /// Weight matrix [in_features, out_features]
    weights: Array2<f32>,

    /// Per-channel alpha values [out_features]
    /// If None, defaults to α=0.5 for all channels
    alpha: Option<Array1<f32>>,

    /// Quantization bit-width (typically 8)
    bits: u8,

    /// Layer name for debugging
    name: Option<String>,

    /// Cached weight statistics for forward pass
    weight_max_per_channel: Array1<f32>,
}

impl QuantizedLinear {
    /// Create a new quantized linear layer
    ///
    /// # Arguments
    /// * `weights` - Weight matrix [in_features, out_features]
    /// * `alpha` - Optional per-channel alpha values [out_features]
    /// * `bits` - Quantization bit-width (8 recommended)
    ///
    /// # Returns
    /// New QuantizedLinear layer
    pub fn new(
        weights: Array2<f32>,
        alpha: Option<Array1<f32>>,
        bits: u8,
    ) -> Self {
        let out_features = weights.ncols();

        // Validate alpha if provided
        if let Some(ref a) = alpha {
            assert_eq!(
                a.len(),
                out_features,
                "Alpha length {} must match output features {}",
                a.len(),
                out_features
            );
        }

        // Precompute weight statistics per channel
        let weight_max_per_channel: Array1<f32> = (0..out_features)
            .map(|j| {
                weights
                    .column(j)
                    .iter()
                    .map(|&w| w.abs())
                    .fold(0.0f32, f32::max)
            })
            .collect();

        Self {
            weights,
            alpha,
            bits,
            name: None,
            weight_max_per_channel,
        }
    }

    /// Create from calibration metadata
    ///
    /// # Arguments
    /// * `weights` - Weight matrix [in_features, out_features]
    /// * `calibration` - Calibration metadata with optimized alpha
    /// * `bits` - Quantization bit-width
    ///
    /// # Returns
    /// New QuantizedLinear with calibrated alpha values
    pub fn from_calibration(
        weights: Array2<f32>,
        calibration: &ProjectionCalibration,
        bits: u8,
    ) -> Self {
        assert_eq!(
            weights.ncols(),
            calibration.alpha.len(),
            "Weight output features {} must match calibration channels {}",
            weights.ncols(),
            calibration.alpha.len()
        );

        let mut layer = Self::new(weights, Some(calibration.alpha.clone()), bits);
        layer.name = Some(format!(
            "{}.{}",
            calibration.layer_name, calibration.projection_name
        ));
        layer
    }

    /// Set layer name for debugging
    pub fn with_name(mut self, name: String) -> Self {
        self.name = Some(name);
        self
    }

    /// Get layer name
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Get input features
    pub fn in_features(&self) -> usize {
        self.weights.nrows()
    }

    /// Get output features
    pub fn out_features(&self) -> usize {
        self.weights.ncols()
    }

    /// Forward pass with quantization
    ///
    /// # Algorithm
    /// 1. Quantize activations globally: X_q with scale s_x
    /// 2. Compute per-channel SQ-Unified scale: s_j = (A / B_j)^α_j
    /// 3. Scale weight columns: W'_j = W_j * s_j
    /// 4. Quantize W' with a SINGLE shared scale s_w across all output
    ///    channels — the per-channel s_j redistributes the shared grid's
    ///    resolution between channels, which is what makes alpha meaningful.
    ///    (Quantizing each column with its own max-derived scale would cancel
    ///    s_j exactly and make alpha a no-op.)
    /// 5. Integer GEMM, then dequantize: Y_j = (X_q @ W'_q[:,j]) * s_x * s_w / s_j
    ///
    /// The product identity (X)(W_j * s_j) / s_j = X W_j keeps the output an
    /// approximation of XW for every alpha; alpha only shifts quantization
    /// error between channels.
    ///
    /// # Arguments
    /// * `input` - Input activations [batch, in_features]
    ///
    /// # Returns
    /// Output activations [batch, out_features]
    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        let batch_size = input.nrows();
        let in_features = input.ncols();
        let out_features = self.out_features();

        assert_eq!(
            in_features,
            self.in_features(),
            "Input features {} must match layer input {}",
            in_features,
            self.in_features()
        );

        // Compute global activation maximum using SIMD when available
        let a_global = if let Some(slice) = input.as_slice() {
            Dispatch::max_abs_f32(slice)
        } else {
            input.iter().map(|&x| x.abs()).fold(0.0f32, f32::max)
        };

        if a_global < 1e-8 {
            // Zero input, return zeros
            return Array2::zeros((batch_size, out_features));
        }

        // Create default alpha if needed (must be owned to avoid lifetime issues)
        let default_alpha = Array1::from_elem(out_features, 0.5);
        let alpha_vec = self.alpha.as_ref().unwrap_or(&default_alpha);

        // Quantize activations once, globally
        let x_q_result = uniform_symmetric_quantize(input, self.bits, None, 1e-8);
        let x_q = x_q_result.quantized;
        let s_x = x_q_result.scale[0];

        // Per-channel SQ-Unified scales and scaled weight matrix W'
        let mut channel_scales = Array1::<f32>::zeros(out_features);
        let mut w_scaled = self.weights.clone();
        for j in 0..out_features {
            let b_j = self.weight_max_per_channel[j];
            let scale = if b_j < 1e-8 {
                1.0 // zero column: any scale works, output stays zero
            } else {
                (a_global / b_j).powf(alpha_vec[j])
            };
            channel_scales[j] = scale;
            w_scaled.column_mut(j).mapv_inplace(|w| w * scale);
        }

        // Quantize W' with a single shared scale across all channels
        let w_q_result = uniform_symmetric_quantize(&w_scaled, self.bits, None, 1e-8);
        let w_q = w_q_result.quantized;
        let s_w = w_q_result.scale[0];

        let mut output = Array2::zeros((batch_size, out_features));

        for j in 0..out_features {
            if self.weight_max_per_channel[j] < 1e-8 {
                continue;
            }

            // Dequantization factor: undo both quantization grids and the
            // per-channel pre-scaling
            let dequant = s_x * s_w / channel_scales[j];

            // Owned column copy so the SIMD kernel gets a contiguous slice
            let w_col = w_q.column(j).to_owned();
            let w_slice = w_col.as_slice();
            for i in 0..batch_size {
                let x_row = x_q.row(i);
                let sum = match (x_row.as_slice(), w_slice) {
                    (Some(xs), Some(ws)) => Dispatch::dot_i32(xs, ws) as f32,
                    _ => {
                        // Fallback to scalar for non-contiguous arrays
                        let mut acc = 0.0f32;
                        for k in 0..in_features {
                            acc += x_row[k] as f32 * w_col[k] as f32;
                        }
                        acc
                    }
                };
                output[[i, j]] = sum * dequant;
            }
        }

        output
    }

    /// Forward pass without quantization (for testing)
    ///
    /// Computes Y = XW directly in FP32 without any quantization.
    /// Used for comparison and accuracy measurement.
    ///
    /// # Arguments
    /// * `input` - Input activations [batch, in_features]
    ///
    /// # Returns
    /// Output activations [batch, out_features]
    pub fn forward_fp32(&self, input: &Array2<f32>) -> Array2<f32> {
        input.dot(&self.weights)
    }

    /// Compute MSE between quantized and FP32 forward pass
    ///
    /// # Arguments
    /// * `input` - Input activations [batch, in_features]
    ///
    /// # Returns
    /// Mean squared error
    pub fn compute_quantization_error(&self, input: &Array2<f32>) -> f32 {
        let y_quantized = self.forward(input);
        let y_fp32 = self.forward_fp32(input);

        let diff = &y_quantized - &y_fp32;
        let mse = diff.iter().map(|&x| x * x).sum::<f32>() / diff.len() as f32;
        mse
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use approx::assert_relative_eq;

    #[test]
    fn test_quantized_linear_creation() {
        let weights = Array2::from_shape_vec((4, 3), vec![
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
            10.0, 11.0, 12.0,
        ]).unwrap();

        let layer = QuantizedLinear::new(weights, None, 8);

        assert_eq!(layer.in_features(), 4);
        assert_eq!(layer.out_features(), 3);
        assert_eq!(layer.bits, 8);
    }

    #[test]
    fn test_forward_shape() {
        let weights = Array2::from_shape_vec((4, 3), (0..12).map(|x| x as f32).collect()).unwrap();
        let layer = QuantizedLinear::new(weights, None, 8);

        let input = Array2::from_shape_vec((2, 4), (0..8).map(|x| x as f32 * 0.1).collect()).unwrap();
        let output = layer.forward(&input);

        assert_eq!(output.shape(), &[2, 3]);
    }

    #[test]
    fn test_forward_with_alpha() {
        let weights = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let alpha = Array1::from_vec(vec![0.0, 1.0]); // Different alpha per channel

        let layer = QuantizedLinear::new(weights, Some(alpha), 8);

        let input = Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).unwrap();
        let output = layer.forward(&input);

        assert_eq!(output.shape(), &[1, 2]);
    }

    #[test]
    fn test_fp32_forward() {
        let weights = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let layer = QuantizedLinear::new(weights.clone(), None, 8);

        let input = Array2::from_shape_vec((1, 2), vec![2.0, 3.0]).unwrap();
        let output = layer.forward_fp32(&input);

        // Expected: [2*1 + 3*3, 2*2 + 3*4] = [11, 16]
        assert_relative_eq!(output[[0, 0]], 11.0, epsilon = 1e-5);
        assert_relative_eq!(output[[0, 1]], 16.0, epsilon = 1e-5);
    }

    #[test]
    fn test_quantization_error_is_finite() {
        let weights = Array2::from_shape_vec((4, 3), (0..12).map(|x| x as f32).collect()).unwrap();
        let layer = QuantizedLinear::new(weights, None, 8);

        let input = Array2::from_shape_vec((2, 4), (0..8).map(|x| x as f32 * 0.1).collect()).unwrap();
        let error = layer.compute_quantization_error(&input);

        assert!(error.is_finite());
        assert!(error >= 0.0);
    }

    #[test]
    fn test_forward_dequantizes_to_fp32_scale() {
        // Regression: forward used to return raw INT8 code products
        // (e.g. 127*127 = 16129 for this input) instead of dequantized values.
        let weights = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        let layer = QuantizedLinear::new(weights, None, 8);

        let input = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        let output = layer.forward(&input);

        assert_relative_eq!(output[[0, 0]], 1.0, epsilon = 0.02);
    }

    #[test]
    fn test_forward_approximates_fp32() {
        // 8-bit quantization error on well-conditioned data should be small
        // relative to the output magnitude.
        let weights = Array2::from_shape_vec(
            (4, 3),
            vec![
                0.5, -1.0, 2.0, //
                1.5, 0.25, -0.75, //
                -2.0, 1.0, 0.5, //
                0.75, -0.5, 1.25,
            ],
        )
        .unwrap();
        let layer = QuantizedLinear::new(weights, None, 8);

        let input =
            Array2::from_shape_vec((2, 4), vec![1.0, -2.0, 0.5, 1.5, -0.25, 0.75, 2.0, -1.0])
                .unwrap();

        let y_q = layer.forward(&input);
        let y_fp = layer.forward_fp32(&input);

        for (q, fp) in y_q.iter().zip(y_fp.iter()) {
            assert!(
                (q - fp).abs() < 0.15,
                "quantized {} deviates from fp32 {}",
                q,
                fp
            );
        }
    }

    #[test]
    fn test_alpha_affects_output() {
        // Regression: per-channel alpha used to cancel out exactly, making
        // α=0 and α=1 produce bit-identical outputs. With shared-grid weight
        // quantization, alpha must redistribute quantization error.
        // Use channels with very different magnitudes so the effect is visible.
        let weights = Array2::from_shape_vec(
            (3, 2),
            vec![
                100.0, 0.011, //
                -50.0, 0.007, //
                75.0, -0.013,
            ],
        )
        .unwrap();
        let input =
            Array2::from_shape_vec((2, 3), vec![0.9, -1.1, 0.6, -0.4, 1.2, -0.8]).unwrap();

        let layer_a0 =
            QuantizedLinear::new(weights.clone(), Some(Array1::from_vec(vec![0.0, 0.0])), 8);
        let layer_a1 =
            QuantizedLinear::new(weights.clone(), Some(Array1::from_vec(vec![1.0, 1.0])), 8);

        let out_a0 = layer_a0.forward(&input);
        let out_a1 = layer_a1.forward(&input);

        let max_diff = (&out_a0 - &out_a1)
            .iter()
            .map(|d| d.abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 0.0,
            "alpha must influence the quantized forward pass"
        );

        // At α=1 all scaled columns share the same max, i.e. per-channel
        // resolution: the tiny channel 1 must reconstruct far better.
        let y_fp = layer_a1.forward_fp32(&input);
        let err_small_channel_a1: f32 = (0..2).map(|i| (out_a1[[i, 1]] - y_fp[[i, 1]]).abs()).sum();
        let err_small_channel_a0: f32 = (0..2).map(|i| (out_a0[[i, 1]] - y_fp[[i, 1]]).abs()).sum();
        assert!(
            err_small_channel_a1 < err_small_channel_a0,
            "α=1 should quantize the small-magnitude channel better ({} vs {})",
            err_small_channel_a1,
            err_small_channel_a0
        );
    }

    #[test]
    fn test_with_name() {
        let weights = Array2::zeros((2, 2));
        let layer = QuantizedLinear::new(weights, None, 8)
            .with_name("layer_0.attn.q_proj".to_string());

        assert_eq!(layer.name(), Some("layer_0.attn.q_proj"));
    }

    #[test]
    #[should_panic(expected = "Alpha length")]
    fn test_alpha_length_mismatch() {
        let weights = Array2::zeros((2, 3));
        let alpha = Array1::from_vec(vec![0.5, 0.5]); // Wrong length

        QuantizedLinear::new(weights, Some(alpha), 8);
    }
}

/// Ternary quantization method
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TernaryMethod {
    /// Ternary-A: Δ = mean(|W|), t = clip(round(W/Δ), -1, 1)
    #[default]
    TernaryA,
    /// Ternary-B: Thresholded - values within ±Δt map to 0
    TernaryB { threshold_coef: u8 }, // threshold = threshold_coef/100 * Δ
}

/// Ternary linear layer with INT8 activations
///
/// Implements Y = XW where W is ternary {-1, 0, +1} and X is INT8.
///
/// # Architecture (per SDS-ADD §5)
/// - Weights: Ternary, stored as bitplanes (2 bits/weight)
/// - Activations: INT8, dynamically quantized per batch
/// - Accumulation: INT32 (safe for d ≤ 16M per SDS-ADD §5.2)
/// - Output: Dequantized to FP32
///
/// # Memory Efficiency
/// Ternary weights use 2 bits/parameter vs 8 bits for INT8:
/// - 4x compression vs INT8
/// - 16x compression vs FP32
///
/// # Example
/// ```no_run
/// use sds_quantization::layers::{TernaryLinear, TernaryMethod};
/// use ndarray::Array2;
///
/// let weights = Array2::zeros((768, 3072));
/// let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);
///
/// let input = Array2::zeros((128, 768)); // [batch, in_features]
/// let output = layer.forward(&input);    // [batch, out_features]
/// ```
#[derive(Debug, Clone)]
pub struct TernaryLinear {
    /// Ternary weights [in_features, out_features]
    weights: TernaryTensor,

    /// Weight scale (Δ) for dequantization
    scale: f32,

    /// Per-channel scales if using per-channel quantization
    per_channel_scales: Option<Array1<f32>>,

    /// Quantization method used
    method: TernaryMethod,

    /// Layer name for debugging
    name: Option<String>,

    /// Use LUT-GEMM acceleration (beneficial for batch inference)
    use_lut: bool,
}

impl TernaryLinear {
    /// Create from pre-quantized TernaryTensor
    ///
    /// Use when weights are already quantized (e.g., loaded from cache).
    pub fn new(weights: TernaryTensor, scale: f32, method: TernaryMethod) -> Self {
        Self {
            weights,
            scale,
            per_channel_scales: None,
            method,
            name: None,
            use_lut: false,
        }
    }

    /// Create from FP32 weights with automatic quantization
    ///
    /// # Arguments
    /// * `weights` - FP32 weight matrix [in_features, out_features]
    /// * `method` - Ternary quantization method
    /// * `name` - Optional layer name
    pub fn from_fp32(
        weights: Array2<f32>,
        method: TernaryMethod,
        name: Option<String>,
    ) -> Self {
        let (ternary, scale) = match method {
            TernaryMethod::TernaryA => {
                let t = ternary_a_quantize(&weights);
                let s = t.scale();
                (t, s)
            }
            TernaryMethod::TernaryB { threshold_coef } => {
                let threshold = threshold_coef as f32 / 100.0;
                let t = ternary_b_quantize(&weights, threshold);
                let s = t.scale();
                (t, s)
            }
        };

        Self {
            weights: ternary,
            scale,
            per_channel_scales: None,
            method,
            name,
            use_lut: false,
        }
    }

    /// Create with per-channel scales (for vector alpha support)
    ///
    /// When integrated with vector alpha calibration, each output channel
    /// may have its own scale factor.
    pub fn with_per_channel_scales(mut self, scales: Array1<f32>) -> Self {
        assert_eq!(
            scales.len(),
            self.weights.ncols(),
            "Scales length {} must match output features {}",
            scales.len(),
            self.weights.ncols()
        );
        self.per_channel_scales = Some(scales);
        self
    }

    /// Enable LUT-GEMM acceleration
    ///
    /// LUT-GEMM precomputes partial sums for groups of ternary weights.
    /// Beneficial for batch inference but adds memory overhead.
    pub fn with_lut(mut self, enable: bool) -> Self {
        self.use_lut = enable;
        self
    }

    /// Set layer name
    pub fn with_name(mut self, name: String) -> Self {
        self.name = Some(name);
        self
    }

    /// Get layer name
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Get input features
    pub fn in_features(&self) -> usize {
        self.weights.nrows()
    }

    /// Get output features
    pub fn out_features(&self) -> usize {
        self.weights.ncols()
    }

    /// Get weight scale
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Get quantization method
    pub fn method(&self) -> TernaryMethod {
        self.method
    }

    /// Get reference to ternary weights
    pub fn weights(&self) -> &TernaryTensor {
        &self.weights
    }

    /// Compute sparsity (fraction of zero weights)
    pub fn sparsity(&self) -> f32 {
        self.weights.sparsity()
    }

    /// Compute memory size in bytes
    pub fn memory_bytes(&self) -> usize {
        // 2 bits per weight stored as 2 BitVecs (mask + sign)
        let num_weights = self.weights.nrows() * self.weights.ncols();
        let bitvec_size = num_weights.div_ceil(8) * 2;
        bitvec_size + std::mem::size_of::<f32>() // + scale
    }

    /// Forward pass
    ///
    /// # Algorithm
    /// 1. Quantize FP32 activations to INT8
    /// 2. Compute Y = X_i8 @ W_ternary using ternary GEMM
    /// 3. Dequantize Y to FP32 with output scaling
    ///
    /// # Arguments
    /// * `input` - Input activations [batch, in_features]
    ///
    /// # Returns
    /// Output activations [batch, out_features]
    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        let batch_size = input.nrows();
        let in_features = input.ncols();
        let out_features = self.out_features();

        assert_eq!(
            in_features,
            self.in_features(),
            "Input features {} must match layer input {}",
            in_features,
            self.in_features()
        );

        // Quantize activations to INT8
        let (x_i8, x_scale) = self.quantize_activations(input);

        // Allocate output buffer
        let mut output = Array2::zeros((batch_size, out_features));

        // Transpose weights for efficient column access
        // TernaryTensor is [in_features, out_features]
        // We need to compute each output[b, j] = dot(x[b], weights[:, j])

        if self.use_lut {
            self.forward_lut(&x_i8, &mut output, x_scale);
        } else {
            self.forward_bitplane(&x_i8, &mut output, x_scale);
        }

        output
    }

    /// Forward pass using bitplane kernels
    fn forward_bitplane(&self, x_i8: &[Vec<i8>], output: &mut Array2<f32>, x_scale: f32) {
        let batch_size = output.nrows();
        let out_features = self.out_features();

        // Get transposed view for column-major access
        let weights_t = self.weights.transpose();

        for b in 0..batch_size {
            let x_row = &x_i8[b];
            let mut out_i32 = vec![0i32; out_features];

            // Compute all output channels at once
            TernaryDispatch::ternary_gemv_i8(&weights_t, x_row, &mut out_i32);

            // Dequantize: Y = (X_i8 @ W_t) * x_scale * w_scale
            // When per_channel_scales is set, it REPLACES the global scale (not multiplies)
            for j in 0..out_features {
                let w_scale = self.per_channel_scales
                    .as_ref()
                    .map(|s| s[j])
                    .unwrap_or(self.scale);
                output[[b, j]] = out_i32[j] as f32 * x_scale * w_scale;
            }
        }
    }

    /// Forward pass using LUT-GEMM acceleration
    fn forward_lut(&self, x_i8: &[Vec<i8>], output: &mut Array2<f32>, x_scale: f32) {
        let batch_size = output.nrows();
        let out_features = self.out_features();

        // LUT group size (4 is optimal for 3^4=81 entries)
        let group_size = 4;

        // Get transposed view for column-major access
        let weights_t = self.weights.transpose();

        for b in 0..batch_size {
            let x_row = &x_i8[b];
            let mut out_i32 = vec![0i32; out_features];

            TernaryDispatch::ternary_gemv_lut(&weights_t, x_row, &mut out_i32, group_size);

            // Dequantize - per_channel_scales REPLACES self.scale when set
            for j in 0..out_features {
                let w_scale = self.per_channel_scales
                    .as_ref()
                    .map(|s| s[j])
                    .unwrap_or(self.scale);
                output[[b, j]] = out_i32[j] as f32 * x_scale * w_scale;
            }
        }
    }

    /// Quantize FP32 activations to INT8
    ///
    /// Uses dynamic quantization: scale = max|X| / 127
    fn quantize_activations(&self, input: &Array2<f32>) -> (Vec<Vec<i8>>, f32) {
        let batch_size = input.nrows();
        let in_features = input.ncols();

        // Compute global activation scale
        let max_abs = if let Some(slice) = input.as_slice() {
            Dispatch::max_abs_f32(slice)
        } else {
            input.iter().map(|&x| x.abs()).fold(0.0f32, f32::max)
        };

        let scale = if max_abs < 1e-8 {
            1.0 // Avoid division by zero
        } else {
            max_abs / 127.0
        };

        // Quantize each row
        let mut x_i8 = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut row = Vec::with_capacity(in_features);
            for i in 0..in_features {
                let scaled = input[[b, i]] / scale;
                let clamped = scaled.clamp(-127.0, 127.0);
                row.push(clamped.round() as i8);
            }
            x_i8.push(row);
        }

        (x_i8, scale)
    }

    /// Forward pass without quantization (for testing)
    ///
    /// Dequantizes ternary weights to FP32 and computes Y = XW.
    pub fn forward_fp32(&self, input: &Array2<f32>) -> Array2<f32> {
        let weights_fp32 = self.weights.dequantize();
        input.dot(&weights_fp32)
    }

    /// Compute MSE between quantized and FP32 forward pass
    pub fn compute_quantization_error(&self, input: &Array2<f32>) -> f32 {
        let y_quantized = self.forward(input);
        let y_fp32 = self.forward_fp32(input);

        let diff = &y_quantized - &y_fp32;
        let mse = diff.iter().map(|&x| x * x).sum::<f32>() / diff.len() as f32;
        mse
    }
}

#[cfg(test)]
mod ternary_tests {
    use super::*;
    use ndarray::Array2;
    use approx::assert_relative_eq;

    #[test]
    fn test_ternary_linear_creation() {
        let weights = Array2::from_shape_fn((4, 3), |(i, j)| {
            ((i + j) as f32 - 3.0) * 0.5
        });

        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);

        assert_eq!(layer.in_features(), 4);
        assert_eq!(layer.out_features(), 3);
    }

    #[test]
    fn test_forward_shape() {
        let weights = Array2::from_shape_fn((8, 4), |(i, j)| {
            ((i * j) as f32 - 10.0) * 0.2
        });
        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);

        let input = Array2::from_shape_fn((2, 8), |(i, j)| {
            (i + j) as f32 * 0.1
        });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), &[2, 4]);
    }

    #[test]
    fn test_ternary_b_creation() {
        let weights = Array2::from_shape_fn((4, 3), |(i, j)| {
            ((i + j) as f32 - 3.0) * 0.5
        });

        let layer = TernaryLinear::from_fp32(
            weights,
            TernaryMethod::TernaryB { threshold_coef: 50 },
            None,
        );

        // Ternary-B with threshold should have higher sparsity
        assert!(layer.sparsity() >= 0.0);
    }

    #[test]
    fn test_sparsity() {
        // Weights with many near-zero values
        let weights = Array2::from_shape_fn((10, 10), |(i, j)| {
            if (i + j) % 3 == 0 { 1.0 } else { 0.01 }
        });

        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);
        let sparsity = layer.sparsity();

        // Should have significant sparsity from small values
        assert!(sparsity >= 0.0 && sparsity <= 1.0);
    }

    #[test]
    fn test_forward_produces_finite_values() {
        let weights = Array2::from_shape_fn((8, 4), |(i, j)| {
            ((i * 17 + j * 13) % 100) as f32 / 50.0 - 1.0
        });
        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);

        let input = Array2::from_shape_fn((3, 8), |(i, j)| {
            ((i * 23 + j * 7) % 100) as f32 / 100.0
        });
        let output = layer.forward(&input);

        for &v in output.iter() {
            assert!(v.is_finite(), "Output contains non-finite value: {}", v);
        }
    }

    #[test]
    fn test_quantization_error_is_bounded() {
        let weights = Array2::from_shape_fn((16, 8), |(i, j)| {
            ((i + j) as f32 - 12.0) * 0.1
        });
        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);

        let input = Array2::from_shape_fn((4, 16), |(i, j)| {
            ((i * j) % 50) as f32 / 25.0 - 1.0
        });
        let error = layer.compute_quantization_error(&input);

        assert!(error.is_finite());
        assert!(error >= 0.0);
    }

    #[test]
    fn test_lut_mode() {
        let weights = Array2::from_shape_fn((16, 8), |(i, j)| {
            ((i + j) as f32 - 12.0) * 0.1
        });

        let layer_normal = TernaryLinear::from_fp32(
            weights.clone(),
            TernaryMethod::TernaryA,
            None,
        );
        let layer_lut = TernaryLinear::from_fp32(
            weights,
            TernaryMethod::TernaryA,
            None,
        ).with_lut(true);

        let input = Array2::from_shape_fn((2, 16), |(i, j)| {
            (i + j) as f32 * 0.1
        });

        let out_normal = layer_normal.forward(&input);
        let out_lut = layer_lut.forward(&input);

        // LUT and normal should produce same results
        for i in 0..out_normal.len() {
            let a = out_normal.iter().nth(i).unwrap();
            let b = out_lut.iter().nth(i).unwrap();
            assert_relative_eq!(a, b, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_with_per_channel_scales() {
        let weights = Array2::from_shape_fn((4, 3), |(i, j)| {
            (i + j) as f32 * 0.5
        });
        let scales = Array1::from_vec(vec![1.0, 2.0, 0.5]);

        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None)
            .with_per_channel_scales(scales);

        let input = Array2::from_shape_fn((1, 4), |(_, j)| j as f32);
        let output = layer.forward(&input);

        assert_eq!(output.shape(), &[1, 3]);
    }

    #[test]
    fn test_memory_bytes() {
        let weights = Array2::zeros((768, 3072));
        let layer = TernaryLinear::from_fp32(weights, TernaryMethod::TernaryA, None);

        let bytes = layer.memory_bytes();
        // 768 * 3072 = 2,359,296 weights
        // 2 bits each = 589,824 bytes for bitplanes
        // Plus scale (4 bytes)
        assert!(bytes > 0);
        assert!(bytes < 768 * 3072 * 4); // Less than FP32
    }
}

// ============================================================================
// Ternary Feed-Forward Network
// ============================================================================

/// FFN activation type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FFNActivation {
    /// GELU (GPT-2, BERT)
    #[default]
    GELU,
    /// SiLU/Swish (Llama, Mistral)
    SiLU,
}

/// FFN architecture type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FFNType {
    /// Standard FFN: x -> up -> act -> down
    /// Used in GPT-2, BERT
    #[default]
    Standard,
    /// Gated FFN: x -> gate * up -> down
    /// Used in Llama, Mistral (gate has SiLU, up is linear, then element-wise multiply)
    Gated,
}

/// Ternary Feed-Forward Network
///
/// The FFN component of transformer layers with ternary weights.
///
/// # Architectures
///
/// ## Standard (GPT-2, BERT)
/// ```text
/// x -> up_proj (d_model -> intermediate) -> activation -> down_proj (intermediate -> d_model)
/// ```
///
/// ## Gated (Llama, Mistral)
/// ```text
/// x -> gate_proj (d_model -> intermediate) -> SiLU
///   -> multiply with: up_proj (d_model -> intermediate)
///   -> down_proj (intermediate -> d_model)
/// ```
///
/// # Example
/// ```no_run
/// use sds_quantization::layers::{TernaryFFN, FFNType, FFNActivation, TernaryMethod};
/// use ndarray::Array2;
///
/// // GPT-2 style FFN
/// let up = Array2::zeros((768, 3072));
/// let down = Array2::zeros((3072, 768));
/// let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);
///
/// let x = Array2::zeros((16, 768));
/// let output = ffn.forward(&x);
/// ```
#[derive(Debug, Clone)]
pub struct TernaryFFN {
    /// Up projection [d_model, intermediate_size]
    up_proj: TernaryLinear,
    /// Down projection [intermediate_size, d_model]
    down_proj: TernaryLinear,
    /// Gate projection for gated FFN [d_model, intermediate_size] (optional)
    gate_proj: Option<TernaryLinear>,
    /// FFN type (standard or gated)
    ffn_type: FFNType,
    /// Activation function
    activation: FFNActivation,
    /// Hidden dimension
    d_model: usize,
    /// Intermediate dimension
    intermediate_size: usize,
    /// Layer name
    name: Option<String>,
}

impl TernaryFFN {
    /// Create a standard FFN (GPT-2, BERT style)
    ///
    /// # Arguments
    /// * `up_weights` - Up projection weights [d_model, intermediate_size]
    /// * `down_weights` - Down projection weights [intermediate_size, d_model]
    /// * `activation` - Activation function (GELU for GPT-2)
    /// * `method` - Ternary quantization method
    pub fn standard(
        up_weights: Array2<f32>,
        down_weights: Array2<f32>,
        activation: FFNActivation,
        method: TernaryMethod,
    ) -> Self {
        let d_model = up_weights.nrows();
        let intermediate_size = up_weights.ncols();

        assert_eq!(down_weights.nrows(), intermediate_size);
        assert_eq!(down_weights.ncols(), d_model);

        Self {
            up_proj: TernaryLinear::from_fp32(up_weights, method, Some("up_proj".to_string())),
            down_proj: TernaryLinear::from_fp32(down_weights, method, Some("down_proj".to_string())),
            gate_proj: None,
            ffn_type: FFNType::Standard,
            activation,
            d_model,
            intermediate_size,
            name: None,
        }
    }

    /// Create a gated FFN (Llama, Mistral style)
    ///
    /// # Arguments
    /// * `gate_weights` - Gate projection weights [d_model, intermediate_size]
    /// * `up_weights` - Up projection weights [d_model, intermediate_size]
    /// * `down_weights` - Down projection weights [intermediate_size, d_model]
    /// * `method` - Ternary quantization method
    pub fn gated(
        gate_weights: Array2<f32>,
        up_weights: Array2<f32>,
        down_weights: Array2<f32>,
        method: TernaryMethod,
    ) -> Self {
        let d_model = gate_weights.nrows();
        let intermediate_size = gate_weights.ncols();

        assert_eq!(up_weights.nrows(), d_model);
        assert_eq!(up_weights.ncols(), intermediate_size);
        assert_eq!(down_weights.nrows(), intermediate_size);
        assert_eq!(down_weights.ncols(), d_model);

        Self {
            up_proj: TernaryLinear::from_fp32(up_weights, method, Some("up_proj".to_string())),
            down_proj: TernaryLinear::from_fp32(down_weights, method, Some("down_proj".to_string())),
            gate_proj: Some(TernaryLinear::from_fp32(gate_weights, method, Some("gate_proj".to_string()))),
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU, // Gated FFN always uses SiLU
            d_model,
            intermediate_size,
            name: None,
        }
    }

    /// Create a standard FFN from pre-created TernaryLinear layers
    ///
    /// This constructor allows building FFN with pre-calibrated TernaryLinear
    /// layers that have per-channel scales applied.
    ///
    /// # Arguments
    /// * `up_proj` - Up projection TernaryLinear
    /// * `down_proj` - Down projection TernaryLinear
    /// * `activation` - Activation function (GELU for GPT-2)
    pub fn from_linears_standard(
        up_proj: TernaryLinear,
        down_proj: TernaryLinear,
        activation: FFNActivation,
    ) -> Self {
        let d_model = up_proj.in_features();
        let intermediate_size = up_proj.out_features();

        Self {
            up_proj,
            down_proj,
            gate_proj: None,
            ffn_type: FFNType::Standard,
            activation,
            d_model,
            intermediate_size,
            name: None,
        }
    }

    /// Create a gated FFN from pre-created TernaryLinear layers
    ///
    /// This constructor allows building FFN with pre-calibrated TernaryLinear
    /// layers that have per-channel scales applied.
    ///
    /// # Arguments
    /// * `gate_proj` - Gate projection TernaryLinear
    /// * `up_proj` - Up projection TernaryLinear
    /// * `down_proj` - Down projection TernaryLinear
    pub fn from_linears_gated(
        gate_proj: TernaryLinear,
        up_proj: TernaryLinear,
        down_proj: TernaryLinear,
    ) -> Self {
        let d_model = gate_proj.in_features();
        let intermediate_size = gate_proj.out_features();

        Self {
            up_proj,
            down_proj,
            gate_proj: Some(gate_proj),
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU, // Gated FFN always uses SiLU
            d_model,
            intermediate_size,
            name: None,
        }
    }

    /// Set layer name
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Get layer name
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Get hidden dimension
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Get intermediate dimension
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    /// Get FFN type
    pub fn ffn_type(&self) -> FFNType {
        self.ffn_type
    }

    /// Compute memory usage in bytes
    pub fn memory_bytes(&self) -> usize {
        self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
            + self.gate_proj.as_ref().map(|g| g.memory_bytes()).unwrap_or(0)
    }

    /// Compute average sparsity
    pub fn average_sparsity(&self) -> f32 {
        match &self.gate_proj {
            Some(gate) => {
                (self.up_proj.sparsity() + self.down_proj.sparsity() + gate.sparsity()) / 3.0
            }
            None => {
                (self.up_proj.sparsity() + self.down_proj.sparsity()) / 2.0
            }
        }
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch * seq, d_model]
    ///
    /// # Returns
    /// Output tensor [batch * seq, d_model]
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        match self.ffn_type {
            FFNType::Standard => self.forward_standard(x),
            FFNType::Gated => self.forward_gated(x),
        }
    }

    /// Standard FFN forward: x -> up -> act -> down
    fn forward_standard(&self, x: &Array2<f32>) -> Array2<f32> {
        // Up projection
        let hidden = self.up_proj.forward(x);

        // Activation
        let activated = match self.activation {
            FFNActivation::GELU => gelu_array(&hidden),
            FFNActivation::SiLU => silu_array(&hidden),
        };

        // Down projection
        self.down_proj.forward(&activated)
    }

    /// Gated FFN forward: (gate(x) * up(x)) -> down
    fn forward_gated(&self, x: &Array2<f32>) -> Array2<f32> {
        let gate = self.gate_proj.as_ref().expect("Gated FFN requires gate_proj");

        // Gate projection with SiLU
        let gate_out = gate.forward(x);
        let gate_activated = silu_array(&gate_out);

        // Up projection (no activation)
        let up_out = self.up_proj.forward(x);

        // Element-wise multiply
        let hidden = &gate_activated * &up_out;

        // Down projection
        self.down_proj.forward(&hidden)
    }

    /// Full-precision forward pass for reference/testing
    pub fn forward_fp32(&self, x: &Array2<f32>) -> Array2<f32> {
        match self.ffn_type {
            FFNType::Standard => {
                let hidden = self.up_proj.forward_fp32(x);
                let activated = match self.activation {
                    FFNActivation::GELU => gelu_array(&hidden),
                    FFNActivation::SiLU => silu_array(&hidden),
                };
                self.down_proj.forward_fp32(&activated)
            }
            FFNType::Gated => {
                let gate = self.gate_proj.as_ref().unwrap();
                let gate_out = gate.forward_fp32(x);
                let gate_activated = silu_array(&gate_out);
                let up_out = self.up_proj.forward_fp32(x);
                let hidden = &gate_activated * &up_out;
                self.down_proj.forward_fp32(&hidden)
            }
        }
    }

    /// Compute MSE between quantized and FP32 forward pass
    pub fn compute_error(&self, x: &Array2<f32>) -> f32 {
        let quantized = self.forward(x);
        let fp32 = self.forward_fp32(x);

        let diff = &quantized - &fp32;
        diff.iter().map(|&v| v * v).sum::<f32>() / diff.len() as f32
    }
}

#[cfg(test)]
mod ffn_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_standard_ffn_creation() {
        let d_model = 64;
        let intermediate = 256;

        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });

        let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);

        assert_eq!(ffn.d_model(), d_model);
        assert_eq!(ffn.intermediate_size(), intermediate);
        assert_eq!(ffn.ffn_type(), FFNType::Standard);
    }

    #[test]
    fn test_gated_ffn_creation() {
        let d_model = 64;
        let intermediate = 256;

        let gate = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
        });
        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
        });

        let ffn = TernaryFFN::gated(gate, up, down, TernaryMethod::TernaryA);

        assert_eq!(ffn.d_model(), d_model);
        assert_eq!(ffn.intermediate_size(), intermediate);
        assert_eq!(ffn.ffn_type(), FFNType::Gated);
    }

    #[test]
    fn test_standard_ffn_forward_shape() {
        let d_model = 64;
        let intermediate = 256;
        let batch_seq = 16;

        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });

        let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);

        let x = Array2::from_shape_fn((batch_seq, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = ffn.forward(&x);
        assert_eq!(output.shape(), &[batch_seq, d_model]);
    }

    #[test]
    fn test_gated_ffn_forward_shape() {
        let d_model = 64;
        let intermediate = 256;
        let batch_seq = 16;

        let gate = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });
        let up = gate.clone();
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });

        let ffn = TernaryFFN::gated(gate, up, down, TernaryMethod::TernaryA);

        let x = Array2::from_shape_fn((batch_seq, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = ffn.forward(&x);
        assert_eq!(output.shape(), &[batch_seq, d_model]);
    }

    #[test]
    fn test_ffn_produces_finite() {
        let d_model = 64;
        let intermediate = 256;

        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });

        let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);

        let x = Array2::from_shape_fn((8, d_model), |(i, j)| {
            (i * d_model + j) as f32 * 0.01
        });

        let output = ffn.forward(&x);

        for &v in output.iter() {
            assert!(v.is_finite(), "Output contains non-finite value: {}", v);
        }
    }

    #[test]
    fn test_ffn_error_bounded() {
        let d_model = 64;
        let intermediate = 256;

        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i + j) as f32 - 160.0) * 0.01
        });

        let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);

        let x = Array2::from_shape_fn((8, d_model), |(i, j)| {
            (i * d_model + j) as f32 * 0.01
        });

        let error = ffn.compute_error(&x);
        assert!(error.is_finite());
        assert!(error >= 0.0);
    }

    #[test]
    fn test_memory_usage() {
        let d_model = 768;
        let intermediate = 3072;

        let up = Array2::zeros((d_model, intermediate));
        let down = Array2::zeros((intermediate, d_model));

        let ffn = TernaryFFN::standard(up, down, FFNActivation::GELU, TernaryMethod::TernaryA);

        let bytes = ffn.memory_bytes();
        assert!(bytes > 0);

        // Standard FFN has 2 projections: up (768*3072) + down (3072*768)
        // Total = 4,718,592 weights, each 2 bits = ~1.2MB
        let fp32_bytes = 2 * d_model * intermediate * 4;
        assert!(bytes < fp32_bytes / 10); // At least 10x compression
    }
}
