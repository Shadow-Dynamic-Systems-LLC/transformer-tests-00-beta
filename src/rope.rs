//! Rotary Position Embeddings (RoPE)
//!
//! Implementation of RoPE for transformer models following SDS-SMOL specification.
//! RoPE applies rotational transformations to Q and K tensors based on position,
//! enabling length generalization without learned position embeddings.
//!
//! # Mathematical Foundation (SDS-SMOL §1.2)
//!
//! ```text
//! RoPE(x, pos) = x * cos(pos * θ_i) + rotate_half(x) * sin(pos * θ_i)
//!
//! where:
//!   θ_i = theta^(-2i/d) for dimension pair i
//!   rotate_half swaps and negates pairs: [x0, x1, x2, x3] → [-x1, x0, -x3, x2]
//! ```
//!
//! # Key Properties
//! - **Relative position encoding**: score(q,k) depends only on relative position
//! - **Norm preservation**: rotation preserves vector norms
//! - **Extrapolation**: can handle positions beyond training length
//!
//! # Example
//! ```no_run
//! use sds_quantization::rope::{RoPEConfig, RoPECache};
//! use ndarray::Array4;
//!
//! let config = RoPEConfig::smollm3();
//! let cache = RoPECache::new(&config);
//!
//! let q = Array4::zeros((1, 16, 32, 128)); // [batch, heads, seq, d_head]
//! let k = Array4::zeros((1, 4, 32, 128));  // GQA: fewer KV heads
//!
//! let positions: Vec<usize> = (0..32).collect();
//! let (q_rotated, k_rotated) = cache.apply_qk(&q, &k, &positions);
//! ```

use ndarray::{Array1, Array2, Array4};

// ============================================================================
// RoPE Configuration
// ============================================================================

/// Scaling method for extended context length
#[derive(Debug, Clone, PartialEq)]
pub enum RoPEScaling {
    /// Linear scaling: divide position by factor
    Linear { factor: f32 },
    /// YARN (Yet Another RoPE extensioN) for long context
    Yarn {
        factor: f32,
        original_max_len: usize,
    },
}

/// Configuration for Rotary Position Embeddings
#[derive(Debug, Clone)]
pub struct RoPEConfig {
    /// Base frequency (theta) - 10000 for standard, 5M for SmolLM3
    pub theta: f32,
    /// Dimension to apply RoPE (number of dims rotated, typically d_head)
    pub dim: usize,
    /// Number of leading non-zero inverse-frequency pairs. Equals `dim/2` for
    /// standard RoPE. For Gemma4 partial/"proportional" RoPE the head is rotated
    /// at full width but only the first `rotary_pairs` frequency pairs are
    /// non-zero (the rest pass through), matching HF's zero-padded `inv_freq`.
    pub rotary_pairs: usize,
    /// Maximum sequence length for precomputation
    pub max_seq_len: usize,
    /// Optional scaling for extended context
    pub scaling: Option<RoPEScaling>,
}

impl RoPEConfig {
    /// Create a new RoPE configuration
    pub fn new(theta: f32, dim: usize, max_seq_len: usize) -> Self {
        Self {
            theta,
            dim,
            rotary_pairs: dim / 2,
            max_seq_len,
            scaling: None,
        }
    }

    /// Set the number of non-zero inverse-frequency pairs (Gemma4 partial/
    /// proportional RoPE zero-pads `inv_freq` beyond `rotary_pairs`).
    pub fn with_rotary_pairs(mut self, rotary_pairs: usize) -> Self {
        self.rotary_pairs = rotary_pairs.min(self.dim / 2);
        self
    }

    /// Create SmolLM3 RoPE configuration
    ///
    /// SmolLM3 uses:
    /// - theta = 5,000,000
    /// - dim = 128 (d_head = 2048/16)
    /// - max_seq_len = 65536
    pub fn smollm3() -> Self {
        Self {
            theta: 5_000_000.0,
            dim: 128,
            rotary_pairs: 64,
            max_seq_len: 65536,
            scaling: None,
        }
    }

    /// Create Llama-style RoPE configuration
    pub fn llama(dim: usize, max_seq_len: usize) -> Self {
        Self {
            theta: 10000.0,
            dim,
            rotary_pairs: dim / 2,
            max_seq_len,
            scaling: None,
        }
    }

    /// Add linear scaling for extended context
    pub fn with_linear_scaling(mut self, factor: f32) -> Self {
        self.scaling = Some(RoPEScaling::Linear { factor });
        self
    }

    /// Add YARN scaling for extended context
    pub fn with_yarn_scaling(mut self, factor: f32, original_max_len: usize) -> Self {
        self.scaling = Some(RoPEScaling::Yarn {
            factor,
            original_max_len,
        });
        self
    }
}

impl Default for RoPEConfig {
    fn default() -> Self {
        Self {
            theta: 10000.0,
            dim: 64,
            rotary_pairs: 32,
            max_seq_len: 2048,
            scaling: None,
        }
    }
}

// ============================================================================
// RoPE Helper Functions
// ============================================================================

/// Rotate half of the dimensions: [x0, x1, x2, x3] → [-x1, x0, -x3, x2]
///
/// This is the key rotation operation in RoPE that creates the rotational
/// structure enabling relative position encoding.
///
/// # Mathematical Background
/// For complex representation z = x0 + i*x1, rotation by θ is:
/// z' = z * e^(iθ) = (x0 + i*x1)(cos θ + i*sin θ)
///    = (x0*cos θ - x1*sin θ) + i*(x0*sin θ + x1*cos θ)
///
/// This is implemented as: x * cos θ + rotate_half(x) * sin θ
/// Rotate the second half into the first with negation — LLaMA/HuggingFace convention.
///
/// Given `x = [x_first | x_second]` of length `d`, returns `[-x_second | x_first]`.
/// This matches the `rotate_half` function in `transformers/models/llama/modeling_llama.py`.
///
/// **Not** the GPT-NeoX interleaved convention `(x[2i], x[2i+1]) → (-x[2i+1], x[2i])`.
pub fn rotate_half(x: &Array1<f32>) -> Array1<f32> {
    let n = x.len();
    assert!(
        n.is_multiple_of(2),
        "rotate_half requires even-length vector"
    );

    let half = n / 2;
    let mut result = Array1::zeros(n);
    // First half  →  -second half
    for i in 0..half {
        result[i] = -x[i + half];
    }
    // Second half →  first half
    for i in 0..half {
        result[i + half] = x[i];
    }
    result
}

/// Compute inverse frequencies: θ_i = theta^(-2i/d)
///
/// # Arguments
/// * `dim` - Number of dimensions rotated (yields `dim/2` frequency pairs)
/// * `rotary_pairs` - Number of leading non-zero frequency pairs; pairs at index
///   `>= rotary_pairs` are set to 0 (pass-through), matching HF's zero-padded
///   `inv_freq` for Gemma4 partial/proportional RoPE. Use `dim/2` for full RoPE.
/// * `theta` - Base frequency (typically 10000)
///
/// # Returns
/// Array of shape [dim/2] containing inverse frequencies
fn compute_inv_freq(dim: usize, rotary_pairs: usize, theta: f32) -> Array1<f32> {
    let half_dim = dim / 2;
    Array1::from_shape_fn(half_dim, |i| {
        if i >= rotary_pairs {
            return 0.0;
        }
        let exponent = -2.0 * (i as f32) / (dim as f32);
        theta.powf(exponent)
    })
}

/// YaRN: dimension index below which `num_rotations` full rotations occur
/// within the original context (HF `find_correction_dim`)
fn yarn_find_correction_dim(
    num_rotations: f32,
    dim: usize,
    theta: f32,
    original_max_len: usize,
) -> f32 {
    let two_pi = 2.0 * std::f32::consts::PI;
    (dim as f32 * (original_max_len as f32 / (num_rotations * two_pi)).ln()) / (2.0 * theta.ln())
}

/// YaRN NTK-by-parts frequency adjustment (HF `yarn` rope_scaling)
///
/// High-frequency dims (many rotations within the original context) keep
/// their base frequency (extrapolation); low-frequency dims are divided by
/// `factor` (interpolation); dims in between blend along a linear ramp.
fn yarn_adjust_inv_freq(
    base_inv_freq: &Array1<f32>,
    factor: f32,
    original_max_len: usize,
    dim: usize,
    theta: f32,
) -> Array1<f32> {
    const BETA_FAST: f32 = 32.0;
    const BETA_SLOW: f32 = 1.0;

    let half_dim = dim / 2;
    let low = yarn_find_correction_dim(BETA_FAST, dim, theta, original_max_len)
        .floor()
        .max(0.0);
    let high = yarn_find_correction_dim(BETA_SLOW, dim, theta, original_max_len)
        .ceil()
        .min((half_dim.saturating_sub(1)) as f32);
    let range = (high - low).max(1e-3);

    Array1::from_shape_fn(half_dim, |i| {
        // ramp: 0 = pure extrapolation (unchanged), 1 = pure interpolation
        let ramp = ((i as f32 - low) / range).clamp(0.0, 1.0);
        let extrapolation = base_inv_freq[i];
        let interpolation = base_inv_freq[i] / factor;
        extrapolation * (1.0 - ramp) + interpolation * ramp
    })
}

/// YaRN attention temperature (HF default: `0.1 * ln(factor) + 1`)
fn yarn_attention_factor(factor: f32) -> f32 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * factor.ln() + 1.0
    }
}

// ============================================================================
// RoPE Cache
// ============================================================================

/// Precomputed RoPE cache for efficient inference
///
/// Stores precomputed cos and sin values for all positions up to max_seq_len.
/// This avoids recomputing trigonometric functions during inference.
///
/// # Memory Layout
/// - `cos_cached`: [max_seq_len, dim/2]
/// - `sin_cached`: [max_seq_len, dim/2]
/// - `inv_freq`: [dim/2]
#[derive(Debug, Clone)]
pub struct RoPECache {
    /// Configuration
    config: RoPEConfig,
    /// Inverse frequencies [dim/2]
    inv_freq: Array1<f32>,
    /// Cached cosine values [max_seq_len, dim/2]
    cos_cached: Array2<f32>,
    /// Cached sine values [max_seq_len, dim/2]
    sin_cached: Array2<f32>,
}

impl RoPECache {
    /// Create a new RoPE cache from configuration
    ///
    /// Scaling modes:
    /// - `Linear`: positions divided by `factor` (uniform interpolation)
    /// - `Yarn`: NTK-by-parts frequency interpolation — high-frequency dims
    ///   are extrapolated (left unchanged), low-frequency dims interpolated
    ///   (divided by `factor`), with a linear ramp between; cos/sin are
    ///   scaled by the YaRN attention temperature `0.1·ln(factor) + 1`.
    ///   Positions are NOT divided. Matches the HuggingFace `yarn`
    ///   rope_scaling implementation with default beta_fast=32, beta_slow=1.
    pub fn new(config: &RoPEConfig) -> Self {
        let base_inv_freq = compute_inv_freq(config.dim, config.rotary_pairs, config.theta);

        let (inv_freq, attention_factor) = match &config.scaling {
            Some(RoPEScaling::Yarn {
                factor,
                original_max_len,
            }) => (
                yarn_adjust_inv_freq(
                    &base_inv_freq,
                    *factor,
                    *original_max_len,
                    config.dim,
                    config.theta,
                ),
                yarn_attention_factor(*factor),
            ),
            _ => (base_inv_freq, 1.0),
        };

        // Precompute cos/sin for all positions
        let half_dim = config.dim / 2;
        let mut cos_cached = Array2::zeros((config.max_seq_len, half_dim));
        let mut sin_cached = Array2::zeros((config.max_seq_len, half_dim));

        for pos in 0..config.max_seq_len {
            // Linear scaling divides positions; YaRN already adjusted the
            // frequencies, so positions stay unscaled
            let scaled_pos = match &config.scaling {
                Some(RoPEScaling::Linear { factor }) => pos as f32 / factor,
                _ => pos as f32,
            };

            for i in 0..half_dim {
                let angle = scaled_pos * inv_freq[i];
                cos_cached[[pos, i]] = angle.cos() * attention_factor;
                sin_cached[[pos, i]] = angle.sin() * attention_factor;
            }
        }

        Self {
            config: config.clone(),
            inv_freq,
            cos_cached,
            sin_cached,
        }
    }

    /// Get the configuration
    pub fn config(&self) -> &RoPEConfig {
        &self.config
    }

    /// Get inverse frequencies [dim/2]
    pub fn inv_freq(&self) -> &Array1<f32> {
        &self.inv_freq
    }

    /// Get cached cosine values [max_seq_len, dim/2]
    pub fn cos_cached(&self) -> &Array2<f32> {
        &self.cos_cached
    }

    /// Get cached sine values [max_seq_len, dim/2]
    pub fn sin_cached(&self) -> &Array2<f32> {
        &self.sin_cached
    }

    /// Apply RoPE to a single 1D vector at a given position
    ///
    /// Formula: RoPE(x, pos) = x * cos(pos * θ_i) + rotate_half(x) * sin(pos * θ_i)
    ///
    /// # Arguments
    /// * `x` - Input vector [dim]
    /// * `position` - Position index
    ///
    /// # Returns
    /// Rotated vector [dim]
    pub fn apply_1d(&self, x: &Array1<f32>, position: usize) -> Array1<f32> {
        assert!(
            position < self.config.max_seq_len,
            "Position {} exceeds max_seq_len {}",
            position,
            self.config.max_seq_len
        );
        assert_eq!(
            x.len(),
            self.config.dim,
            "Input dimension mismatch: expected {}, got {}",
            self.config.dim,
            x.len()
        );

        let half_dim = self.config.dim / 2;
        let mut result = Array1::zeros(self.config.dim);

        // Split rotation: pair (i, i + half_dim) — LLaMA/HuggingFace convention
        for i in 0..half_dim {
            let cos_val = self.cos_cached[[position, i]];
            let sin_val = self.sin_cached[[position, i]];

            result[i] = x[i] * cos_val + (-x[i + half_dim]) * sin_val;
            result[i + half_dim] = x[i + half_dim] * cos_val + x[i] * sin_val;
        }

        result
    }

    /// Apply RoPE to a single row (used internally)
    fn apply_row(&self, row: &[f32], position: usize, output: &mut [f32]) {
        let half_dim = self.config.dim / 2;

        // Split rotation: pair (i, i + half_dim) — LLaMA/HuggingFace convention
        for i in 0..half_dim {
            let cos_val = self.cos_cached[[position, i]];
            let sin_val = self.sin_cached[[position, i]];

            output[i] = row[i] * cos_val + (-row[i + half_dim]) * sin_val;
            output[i + half_dim] = row[i + half_dim] * cos_val + row[i] * sin_val;
        }
    }

    /// Apply RoPE to Q and K tensors
    ///
    /// # Arguments
    /// * `q` - Query tensor [batch, n_heads, seq_len, d_head]
    /// * `k` - Key tensor [batch, n_kv_heads, seq_len, d_head]
    /// * `positions` - Position indices for each sequence position
    ///
    /// # Returns
    /// Tuple of (rotated_q, rotated_k) with same shapes as inputs
    pub fn apply_qk(
        &self,
        q: &Array4<f32>,
        k: &Array4<f32>,
        positions: &[usize],
    ) -> (Array4<f32>, Array4<f32>) {
        let (batch, n_q_heads, seq_len, d_head) =
            (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
        let n_kv_heads = k.shape()[1];

        assert_eq!(seq_len, positions.len(), "Position count mismatch");
        assert_eq!(d_head, self.config.dim, "d_head dimension mismatch");

        let mut q_rotated = Array4::zeros(q.raw_dim());
        let mut k_rotated = Array4::zeros(k.raw_dim());

        // Apply RoPE to Q
        for b in 0..batch {
            for h in 0..n_q_heads {
                for (t, &pos) in positions.iter().enumerate() {
                    let q_slice: Vec<f32> = (0..d_head).map(|d| q[[b, h, t, d]]).collect();
                    let mut q_out = vec![0.0f32; d_head];
                    self.apply_row(&q_slice, pos, &mut q_out);
                    for d in 0..d_head {
                        q_rotated[[b, h, t, d]] = q_out[d];
                    }
                }
            }
        }

        // Apply RoPE to K
        for b in 0..batch {
            for h in 0..n_kv_heads {
                for (t, &pos) in positions.iter().enumerate() {
                    let k_slice: Vec<f32> = (0..d_head).map(|d| k[[b, h, t, d]]).collect();
                    let mut k_out = vec![0.0f32; d_head];
                    self.apply_row(&k_slice, pos, &mut k_out);
                    for d in 0..d_head {
                        k_rotated[[b, h, t, d]] = k_out[d];
                    }
                }
            }
        }

        (q_rotated, k_rotated)
    }

    /// Apply RoPE to a 2D tensor [seq_len, d_head] at given positions
    ///
    /// Useful for applying RoPE before reshaping to multi-head format.
    pub fn apply_2d(&self, x: &Array2<f32>, positions: &[usize]) -> Array2<f32> {
        let (seq_len, d_head) = (x.shape()[0], x.shape()[1]);
        assert_eq!(seq_len, positions.len(), "Position count mismatch");
        assert_eq!(d_head, self.config.dim, "Dimension mismatch");

        let mut result = Array2::zeros((seq_len, d_head));

        for (t, &pos) in positions.iter().enumerate() {
            let row: Vec<f32> = (0..d_head).map(|d| x[[t, d]]).collect();
            let mut out = vec![0.0f32; d_head];
            self.apply_row(&row, pos, &mut out);
            for d in 0..d_head {
                result[[t, d]] = out[d];
            }
        }

        result
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_rotate_half_basic() {
        // Split rotation: [-x_second | x_first]
        // x = [1, 2, 3, 4] → first=[1,2], second=[3,4] → [-3, -4, 1, 2]
        let x = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let rotated = rotate_half(&x);
        assert_eq!(rotated.to_vec(), vec![-3.0, -4.0, 1.0, 2.0]);
    }

    #[test]
    fn test_rotate_half_8_elements() {
        // Split rotation: [-x_second | x_first]
        // x = [1..8] → first=[1,2,3,4], second=[5,6,7,8] → [-5,-6,-7,-8, 1,2,3,4]
        let x = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let rotated = rotate_half(&x);
        assert_eq!(
            rotated.to_vec(),
            vec![-5.0, -6.0, -7.0, -8.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn test_inv_freq_computation() {
        let inv_freq = compute_inv_freq(8, 4, 10000.0);
        assert_eq!(inv_freq.len(), 4);

        // θ_0 = 10000^0 = 1.0
        assert_relative_eq!(inv_freq[0], 1.0, epsilon = 1e-5);

        // Frequencies should be decreasing
        assert!(inv_freq[0] > inv_freq[1]);
        assert!(inv_freq[1] > inv_freq[2]);
        assert!(inv_freq[2] > inv_freq[3]);
    }

    #[test]
    fn test_rope_cache_dimensions() {
        let config = RoPEConfig::new(10000.0, 64, 100);
        let cache = RoPECache::new(&config);

        assert_eq!(cache.inv_freq().len(), 32);
        assert_eq!(cache.cos_cached().shape(), &[100, 32]);
        assert_eq!(cache.sin_cached().shape(), &[100, 32]);
    }

    #[test]
    fn test_rope_preserves_norm() {
        let config = RoPEConfig::new(10000.0, 64, 100);
        let cache = RoPECache::new(&config);

        let x = Array1::from_shape_fn(64, |i| (i as f32 + 1.0) * 0.1);
        let norm_before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();

        let x_rotated = cache.apply_1d(&x, 42);
        let norm_after: f32 = x_rotated.iter().map(|v| v * v).sum::<f32>().sqrt();

        assert_relative_eq!(norm_before, norm_after, epsilon = 1e-4);
    }

    #[test]
    fn test_rope_position_zero() {
        let config = RoPEConfig::new(10000.0, 64, 100);
        let cache = RoPECache::new(&config);

        let x = Array1::from_shape_fn(64, |i| (i as f32 + 1.0) * 0.1);
        let x_rotated = cache.apply_1d(&x, 0);

        // At position 0, cos(0) = 1, sin(0) = 0, so x should be unchanged
        for (orig, rotated) in x.iter().zip(x_rotated.iter()) {
            assert_relative_eq!(orig, rotated, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_smollm3_config() {
        let config = RoPEConfig::smollm3();
        assert_eq!(config.theta, 5_000_000.0);
        assert_eq!(config.dim, 128);
        assert_eq!(config.max_seq_len, 65536);
    }

    #[test]
    fn test_apply_qk_shapes() {
        let config = RoPEConfig::new(10000.0, 64, 128);
        let cache = RoPECache::new(&config);

        let q = Array4::zeros((2, 8, 16, 64));
        let k = Array4::zeros((2, 2, 16, 64)); // GQA

        let positions: Vec<usize> = (0..16).collect();
        let (q_rot, k_rot) = cache.apply_qk(&q, &k, &positions);

        assert_eq!(q_rot.shape(), &[2, 8, 16, 64]);
        assert_eq!(k_rot.shape(), &[2, 2, 16, 64]);
    }

    #[test]
    fn test_relative_position_property() {
        let config = RoPEConfig::new(10000.0, 64, 100);
        let cache = RoPECache::new(&config);

        let q = Array1::from_shape_fn(64, |i| (i as f32 + 1.0) * 0.1);
        let k = q.clone();

        // Score at (0, 5) should equal score at (10, 15)
        let q_rot_0 = cache.apply_1d(&q, 0);
        let k_rot_5 = cache.apply_1d(&k, 5);
        let score_05: f32 = q_rot_0.iter().zip(k_rot_5.iter()).map(|(a, b)| a * b).sum();

        let q_rot_10 = cache.apply_1d(&q, 10);
        let k_rot_15 = cache.apply_1d(&k, 15);
        let score_1015: f32 = q_rot_10
            .iter()
            .zip(k_rot_15.iter())
            .map(|(a, b)| a * b)
            .sum();

        assert_relative_eq!(score_05, score_1015, epsilon = 1e-3);
    }

    #[test]
    fn test_linear_scaling() {
        let config = RoPEConfig::new(10000.0, 64, 100).with_linear_scaling(2.0);

        let cache = RoPECache::new(&config);

        // Should not panic and should have valid values
        assert!(cache.cos_cached().iter().all(|v| v.is_finite()));
        assert!(cache.sin_cached().iter().all(|v| v.is_finite()));
    }
}
