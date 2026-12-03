//! Normalization layers and activation functions for ternary inference
//!
//! These are "boundary operations" that remain in FP32 per SDS-ADD §5.2.
//! They are applied at the edges of quantized computation to maintain numerical stability.
//!
//! # Layers
//! - `RMSNorm`: Root Mean Square normalization (Llama, Mistral)
//! - `LayerNorm`: Standard layer normalization (GPT-2, BERT)
//!
//! # Activations
//! - `gelu`: Gaussian Error Linear Unit (GPT-2, BERT)
//! - `silu`: Sigmoid Linear Unit / Swish (Llama, Mistral)
//!
//! # FP32 Boundary Rationale
//! Normalization and activation functions involve:
//! - Division (unbounded dynamic range)
//! - Exponentials (numerical sensitivity)
//! - Square roots (precision requirements)
//!
//! Keeping these in FP32 preserves numerical stability while ternary/INT8 handles bulk computation.

use ndarray::{Array1, Array2};

/// Root Mean Square Layer Normalization
///
/// Used in Llama, Mistral, and other modern transformers.
///
/// # Formula
/// ```text
/// RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight
/// ```
///
/// Unlike LayerNorm, RMSNorm doesn't subtract the mean, making it faster
/// while maintaining similar effectiveness.
///
/// # Parameters
/// - `weight`: Scale parameter (gamma), shape [d_model]
/// - `eps`: Small constant for numerical stability
#[derive(Debug, Clone)]
pub struct RMSNorm {
    /// Scale parameter (gamma)
    weight: Array1<f32>,
    /// Epsilon for numerical stability
    eps: f32,
    /// Hidden dimension
    d_model: usize,
}

impl RMSNorm {
    /// Create a new RMSNorm layer
    ///
    /// # Arguments
    /// * `weight` - Scale parameter [d_model]
    /// * `eps` - Epsilon (default 1e-6)
    pub fn new(weight: Array1<f32>, eps: f32) -> Self {
        let d_model = weight.len();
        Self { weight, eps, d_model }
    }

    /// Create with ones initialization
    pub fn ones(d_model: usize, eps: f32) -> Self {
        Self::new(Array1::ones(d_model), eps)
    }

    /// Get hidden dimension
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch * seq, d_model]
    ///
    /// # Returns
    /// Normalized output [batch * seq, d_model]
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let (batch_seq, d_model) = x.dim();
        assert_eq!(d_model, self.d_model, "Input dimension mismatch");

        let mut output = Array2::zeros((batch_seq, d_model));

        for i in 0..batch_seq {
            // Compute RMS: sqrt(mean(x^2) + eps)
            let mut sum_sq = 0.0f32;
            for j in 0..d_model {
                sum_sq += x[[i, j]] * x[[i, j]];
            }
            let rms = (sum_sq / d_model as f32 + self.eps).sqrt();

            // Normalize and scale
            for j in 0..d_model {
                output[[i, j]] = (x[[i, j]] / rms) * self.weight[j];
            }
        }

        output
    }
}

/// Standard Layer Normalization
///
/// Used in GPT-2, BERT, and many transformers.
///
/// # Formula
/// ```text
/// LayerNorm(x) = ((x - mean(x)) / sqrt(var(x) + eps)) * weight + bias
/// ```
///
/// # Parameters
/// - `weight`: Scale parameter (gamma), shape [d_model]
/// - `bias`: Shift parameter (beta), shape [d_model]
/// - `eps`: Small constant for numerical stability
#[derive(Debug, Clone)]
pub struct LayerNorm {
    /// Scale parameter (gamma)
    weight: Array1<f32>,
    /// Shift parameter (beta)
    bias: Array1<f32>,
    /// Epsilon for numerical stability
    eps: f32,
    /// Hidden dimension
    d_model: usize,
}

impl LayerNorm {
    /// Create a new LayerNorm layer
    ///
    /// # Arguments
    /// * `weight` - Scale parameter [d_model]
    /// * `bias` - Shift parameter [d_model]
    /// * `eps` - Epsilon (default 1e-5)
    pub fn new(weight: Array1<f32>, bias: Array1<f32>, eps: f32) -> Self {
        assert_eq!(weight.len(), bias.len(), "Weight and bias must have same length");
        let d_model = weight.len();
        Self { weight, bias, eps, d_model }
    }

    /// Create with default initialization (weight=1, bias=0)
    pub fn default_init(d_model: usize, eps: f32) -> Self {
        Self::new(
            Array1::ones(d_model),
            Array1::zeros(d_model),
            eps,
        )
    }

    /// Get hidden dimension
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch * seq, d_model]
    ///
    /// # Returns
    /// Normalized output [batch * seq, d_model]
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let (batch_seq, d_model) = x.dim();
        assert_eq!(d_model, self.d_model, "Input dimension mismatch");

        let mut output = Array2::zeros((batch_seq, d_model));

        for i in 0..batch_seq {
            // Compute mean
            let mut mean = 0.0f32;
            for j in 0..d_model {
                mean += x[[i, j]];
            }
            mean /= d_model as f32;

            // Compute variance
            let mut var = 0.0f32;
            for j in 0..d_model {
                let diff = x[[i, j]] - mean;
                var += diff * diff;
            }
            var /= d_model as f32;

            // Normalize, scale, and shift
            let inv_std = 1.0 / (var + self.eps).sqrt();
            for j in 0..d_model {
                output[[i, j]] = ((x[[i, j]] - mean) * inv_std) * self.weight[j] + self.bias[j];
            }
        }

        output
    }
}

/// GELU activation function
///
/// Gaussian Error Linear Unit, used in GPT-2, BERT.
///
/// # Formula (approximate)
/// ```text
/// GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
/// ```
///
/// This is the "fast" approximation used in most implementations.
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2/π)
    const COEF: f32 = 0.044715;

    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEF * x * x * x)).tanh())
}

/// GELU activation for an array
pub fn gelu_array(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(gelu)
}

/// SiLU (Swish) activation function
///
/// Sigmoid Linear Unit, used in Llama, Mistral.
///
/// # Formula
/// ```text
/// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
/// ```
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SiLU activation for an array
pub fn silu_array(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(silu)
}

/// ReLU activation function
///
/// Rectified Linear Unit, simple and efficient.
///
/// # Formula
/// ```text
/// ReLU(x) = max(0, x)
/// ```
pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// ReLU activation for an array
pub fn relu_array(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(relu)
}

/// Softmax over the last dimension
///
/// # Formula
/// ```text
/// softmax(x)_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
/// ```
///
/// Uses max subtraction for numerical stability.
pub fn softmax_1d(x: &Array1<f32>) -> Array1<f32> {
    let max_val = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exp_x = x.mapv(|v| (v - max_val).exp());
    let sum: f32 = exp_x.sum();
    if sum > 0.0 {
        exp_x / sum
    } else {
        Array1::zeros(x.len())
    }
}

/// Softmax over the last dimension of a 2D array
pub fn softmax_2d(x: &Array2<f32>) -> Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = Array2::zeros((rows, cols));

    for i in 0..rows {
        let row = x.row(i).to_owned();
        let softmax_row = softmax_1d(&row);
        for j in 0..cols {
            output[[i, j]] = softmax_row[j];
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_rmsnorm_basic() {
        let weight = Array1::ones(4);
        let norm = RMSNorm::new(weight, 1e-6);

        let x = Array2::from_shape_vec((2, 4), vec![
            1.0, 2.0, 3.0, 4.0,
            0.0, 1.0, 0.0, 1.0,
        ]).unwrap();

        let output = norm.forward(&x);
        assert_eq!(output.shape(), &[2, 4]);

        // Check that outputs are finite
        for &v in output.iter() {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_rmsnorm_normalized_rms() {
        let weight = Array1::ones(4);
        let norm = RMSNorm::new(weight, 1e-6);

        let x = Array2::from_shape_vec((1, 4), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let output = norm.forward(&x);

        // For uniform input, RMS = 1, so output = input
        for &v in output.iter() {
            assert_relative_eq!(v, 1.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_layernorm_basic() {
        let weight = Array1::ones(4);
        let bias = Array1::zeros(4);
        let norm = LayerNorm::new(weight, bias, 1e-5);

        let x = Array2::from_shape_vec((2, 4), vec![
            1.0, 2.0, 3.0, 4.0,
            0.0, 1.0, 0.0, 1.0,
        ]).unwrap();

        let output = norm.forward(&x);
        assert_eq!(output.shape(), &[2, 4]);

        // Check that outputs are finite
        for &v in output.iter() {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_layernorm_zero_mean() {
        let weight = Array1::ones(4);
        let bias = Array1::zeros(4);
        let norm = LayerNorm::new(weight, bias, 1e-5);

        let x = Array2::from_shape_vec((1, 4), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let output = norm.forward(&x);

        // Output should have approximately zero mean
        let mean: f32 = output.iter().sum::<f32>() / 4.0;
        assert_relative_eq!(mean, 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_layernorm_unit_variance() {
        let weight = Array1::ones(4);
        let bias = Array1::zeros(4);
        let norm = LayerNorm::new(weight, bias, 1e-5);

        let x = Array2::from_shape_vec((1, 4), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let output = norm.forward(&x);

        // Output should have approximately unit variance
        let mean: f32 = output.iter().sum::<f32>() / 4.0;
        let var: f32 = output.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        assert_relative_eq!(var, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_gelu() {
        // GELU(0) = 0
        assert_relative_eq!(gelu(0.0), 0.0, epsilon = 1e-5);

        // GELU is approximately linear for large positive x
        let large_x = gelu(3.0);
        assert!(large_x > 2.9 && large_x < 3.1);

        // GELU is approximately 0 for large negative x
        let neg_x = gelu(-3.0);
        assert!(neg_x.abs() < 0.01);
    }

    #[test]
    fn test_silu() {
        // SiLU(0) = 0
        assert_relative_eq!(silu(0.0), 0.0, epsilon = 1e-5);

        // SiLU is approximately linear for large positive x
        let large_x = silu(3.0);
        assert!(large_x > 2.8);

        // SiLU is approximately 0 for large negative x
        let neg_x = silu(-3.0);
        assert!(neg_x.abs() < 0.2);
    }

    #[test]
    fn test_relu() {
        assert_eq!(relu(0.0), 0.0);
        assert_eq!(relu(1.0), 1.0);
        assert_eq!(relu(-1.0), 0.0);
        assert_eq!(relu(100.0), 100.0);
    }

    #[test]
    fn test_softmax_1d() {
        let x = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let probs = softmax_1d(&x);

        // Sum should be 1
        assert_relative_eq!(probs.sum(), 1.0, epsilon = 1e-5);

        // All values should be positive
        for &p in probs.iter() {
            assert!(p > 0.0);
        }

        // Ordering should be preserved
        assert!(probs[2] > probs[1]);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn test_softmax_2d() {
        let x = Array2::from_shape_vec((2, 3), vec![
            1.0, 2.0, 3.0,
            0.0, 0.0, 0.0,
        ]).unwrap();
        let probs = softmax_2d(&x);

        // Each row should sum to 1
        for i in 0..2 {
            let row_sum: f32 = (0..3).map(|j| probs[[i, j]]).sum();
            assert_relative_eq!(row_sum, 1.0, epsilon = 1e-5);
        }

        // Uniform input should give uniform output
        for j in 0..3 {
            assert_relative_eq!(probs[[1, j]], 1.0 / 3.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_gelu_array() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = gelu_array(&x);

        assert_eq!(output.shape(), x.shape());
        assert_relative_eq!(output[[0, 0]], gelu(0.0), epsilon = 1e-5);
        assert_relative_eq!(output[[0, 1]], gelu(1.0), epsilon = 1e-5);
    }

    #[test]
    fn test_silu_array() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = silu_array(&x);

        assert_eq!(output.shape(), x.shape());
        assert_relative_eq!(output[[0, 0]], silu(0.0), epsilon = 1e-5);
        assert_relative_eq!(output[[0, 1]], silu(1.0), epsilon = 1e-5);
    }
}
