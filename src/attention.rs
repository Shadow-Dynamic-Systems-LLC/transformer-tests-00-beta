//! Quantized Multi-Head Attention Implementation
//!
//! Implements SDS-ATTN specification for quantized attention computation:
//! - Q/K/V projections with per-head quantization
//! - 32-bit integer accumulation for score computation (QK^T)
//! - Flexible quantization modes (per-head, per-token, global)
//! - Integration with KV-cache for autoregressive decoding
//!
//! # Mathematical Definitions (SDS-ATTN)
//!
//! ## Score Computation
//! ```text
//! S = QK^T ≈ (Q^(q) K^(q)T)(s_Q · s_K)
//! ```
//! Where Q^(q), K^(q) are integer-valued and multiplication uses ≥32-bit accumulation.
//!
//! ## Quantization
//! ```text
//! Z^(q) = clip(round(Z / s_Z), -Q_max, Q_max)
//! Ẑ = Z^(q) · s_Z
//! ```

use ndarray::{Array1, Array2, Array4, s};

use crate::kv_cache::{KVCache, KVCacheConfig, CacheError};
use crate::kernels::Dispatch;
use crate::layers::{TernaryLinear, TernaryMethod};

/// Configuration for quantized attention layer
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    /// Model dimension (d_model)
    pub d_model: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Dimension per head (typically d_model / n_heads)
    pub d_head: usize,
    /// Bit-width for Q and K projections (k_QK)
    pub bits_qk: u8,
    /// Bit-width for V projection (k_V, can differ from k_QK)
    pub bits_v: u8,
    /// Quantization mode for Q/K tensors
    pub qk_mode: QuantizationMode,
    /// Quantization mode for V tensor
    pub v_mode: QuantizationMode,
    /// Whether to use KV-caching for autoregressive decoding
    pub use_kv_cache: bool,
    /// Maximum sequence length (for cache preallocation)
    pub max_seq_len: Option<usize>,
}

impl AttentionConfig {
    /// Create a new attention configuration
    ///
    /// # Panics
    /// Panics if d_model is not divisible by n_heads
    pub fn new(d_model: usize, n_heads: usize, bits_qk: u8, bits_v: u8) -> Self {
        assert!(
            d_model.is_multiple_of(n_heads),
            "d_model ({}) must be divisible by n_heads ({})",
            d_model,
            n_heads
        );
        Self {
            d_model,
            n_heads,
            d_head: d_model / n_heads,
            bits_qk,
            bits_v,
            qk_mode: QuantizationMode::PerHead,
            v_mode: QuantizationMode::PerHead,
            use_kv_cache: false,
            max_seq_len: None,
        }
    }

    /// Create configuration for GPT-2 Small (768 dim, 12 heads)
    pub fn gpt2_small(bits_qk: u8, bits_v: u8) -> Self {
        Self::new(768, 12, bits_qk, bits_v)
    }

    /// Create configuration for GPT-2 Medium (1024 dim, 16 heads)
    pub fn gpt2_medium(bits_qk: u8, bits_v: u8) -> Self {
        Self::new(1024, 16, bits_qk, bits_v)
    }

    /// Enable KV-caching with specified maximum sequence length
    pub fn with_kv_cache(mut self, max_seq_len: usize) -> Self {
        self.use_kv_cache = true;
        self.max_seq_len = Some(max_seq_len);
        self
    }

    /// Set quantization mode for Q/K tensors
    pub fn with_qk_mode(mut self, mode: QuantizationMode) -> Self {
        self.qk_mode = mode;
        self
    }

    /// Set quantization mode for V tensor
    pub fn with_v_mode(mut self, mode: QuantizationMode) -> Self {
        self.v_mode = mode;
        self
    }
}

/// Quantization granularity mode (SDS-ATTN Section 9)
///
/// Determines how scale factors are computed and applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationMode {
    /// Per-head: one scale per attention head [n_heads]
    /// Each attention head independently computes: s_{Z,h} = max|Z_h| / Q_max
    PerHead,
    /// Per-token: one scale per token position [seq_len]
    /// Computed per batch index (b) and token index (t): s_{Z,(b,t)} = max|Z_{b,t,:}| / Q_max
    /// Improves dynamic range for long sequence inference
    PerToken,
    /// Per-head-per-token: finest granularity [n_heads, seq_len]
    /// Combines per-head and per-token for maximum precision
    PerHeadPerToken,
    /// Global: single scale for entire tensor
    /// Simplest mode, one scale factor per tensor
    Global,
}

/// Scale information with mode-specific storage
///
/// Stores quantization scale factors in the appropriate format
/// based on the quantization mode used.
#[derive(Debug, Clone)]
pub enum ScaleInfo {
    /// Single global scale factor
    Global(f32),
    /// Per-head scales [n_heads]
    PerHead(Array1<f32>),
    /// Per-token scales [seq_len]
    PerToken(Array1<f32>),
    /// Per-head-per-token scales [n_heads, seq_len]
    PerHeadPerToken(Array2<f32>),
}

impl ScaleInfo {
    /// Get scale for a specific head and token position
    pub fn get_scale(&self, head: usize, token: usize) -> f32 {
        match self {
            ScaleInfo::Global(s) => *s,
            ScaleInfo::PerHead(scales) => scales[head],
            ScaleInfo::PerToken(scales) => scales[token],
            ScaleInfo::PerHeadPerToken(scales) => scales[[head, token]],
        }
    }

    /// Get the number of scale values
    pub fn len(&self) -> usize {
        match self {
            ScaleInfo::Global(_) => 1,
            ScaleInfo::PerHead(s) => s.len(),
            ScaleInfo::PerToken(s) => s.len(),
            ScaleInfo::PerHeadPerToken(s) => s.len(),
        }
    }

    /// Check if scale info is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Quantized tensor with integer values and scale information
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    /// Quantized integer values
    pub values: Array4<i32>,
    /// Scale factors for dequantization
    pub scales: ScaleInfo,
    /// Bit-width used for quantization
    pub bits: u8,
}

impl QuantizedTensor {
    /// Create a new quantized tensor
    pub fn new(values: Array4<i32>, scales: ScaleInfo, bits: u8) -> Self {
        Self { values, scales, bits }
    }

    /// Get shape of the tensor
    pub fn shape(&self) -> (usize, usize, usize, usize) {
        let s = self.values.shape();
        (s[0], s[1], s[2], s[3])
    }

    /// Dequantize to floating point
    pub fn dequantize(&self) -> Array4<f32> {
        let (batch, n_heads, seq_len, d_head) = self.shape();
        let mut result = Array4::<f32>::zeros((batch, n_heads, seq_len, d_head));

        for b in 0..batch {
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let scale = self.scales.get_scale(h, t);
                    for d in 0..d_head {
                        result[[b, h, t, d]] = self.values[[b, h, t, d]] as f32 * scale;
                    }
                }
            }
        }

        result
    }
}

/// Result of attention score computation
#[derive(Debug)]
pub struct ScoreComputationResult {
    /// Raw attention scores (pre-softmax) as i32
    /// Shape: [batch, n_heads, seq_q, seq_k]
    pub scores_int32: Array4<i32>,
    /// Q scales used for computation
    pub q_scales: ScaleInfo,
    /// K scales used for computation
    pub k_scales: ScaleInfo,
    /// Softmax temperature (1/sqrt(d_head))
    pub softmax_scale: f32,
}

impl ScoreComputationResult {
    /// Dequantize scores to FP32 for softmax computation
    ///
    /// Formula: score_fp = score_i32 * s_q * s_k * softmax_scale
    pub fn dequantize(&self) -> Array4<f32> {
        reconstruct_scores_fp32(
            &self.scores_int32,
            &self.q_scales,
            &self.k_scales,
            self.softmax_scale,
        )
    }
}

/// Output from attention forward pass
#[derive(Debug)]
pub struct AttentionOutput {
    /// Pre-softmax scores in FP32 [batch, n_heads, seq_q, seq_k]
    pub scores: Array4<f32>,
    /// Quantized Q tensor for debugging/analysis
    pub q_quantized: QuantizedTensor,
    /// Quantized K tensor (can be cached)
    pub k_quantized: QuantizedTensor,
    /// Quantized V tensor (can be cached)
    pub v_quantized: QuantizedTensor,
}

// ============================================================================
// Quantized Attention Layer
// ============================================================================

/// Quantized multi-head attention layer (SDS-ATTN)
///
/// Implements attention with:
/// - Quantized Q, K, V projections with per-head alpha
/// - 32-bit integer score computation (QK^T)
/// - Flexible quantization modes (per-head, per-token, global)
///
/// # Architecture
/// - Q projection: [d_model, d_model] -> query tensor
/// - K projection: [d_model, d_model] -> key tensor
/// - V projection: [d_model, d_model] -> value tensor
/// - Score computation: QK^T with 32-bit accumulation
/// - Softmax: handled externally (returns pre-softmax scores)
///
/// # Example
/// ```no_run
/// use sds_quantization::attention::{QuantizedAttention, AttentionConfig};
/// use ndarray::Array2;
///
/// let config = AttentionConfig::gpt2_small(8, 8);
/// let q_weights = Array2::zeros((768, 768));
/// let k_weights = Array2::zeros((768, 768));
/// let v_weights = Array2::zeros((768, 768));
///
/// let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);
///
/// let hidden = Array2::zeros((32, 768)); // [batch*seq, d_model]
/// let output = attn.forward_prefill(&hidden, 4, 8); // batch=4, seq=8
/// ```
#[derive(Debug, Clone)]
pub struct QuantizedAttention {
    /// Configuration
    config: AttentionConfig,

    /// Q projection weights [d_model, d_model]
    q_weights: Array2<f32>,
    /// K projection weights [d_model, d_model]
    k_weights: Array2<f32>,
    /// V projection weights [d_model, d_model]
    v_weights: Array2<f32>,

    /// Per-head alpha for Q (one per head)
    q_alpha_per_head: Array1<f32>,
    /// Per-head alpha for K (one per head)
    k_alpha_per_head: Array1<f32>,
    /// Per-head alpha for V (one per head)
    v_alpha_per_head: Array1<f32>,

    /// Softmax temperature (1/sqrt(d_head))
    softmax_scale: f32,

    /// Layer name for debugging
    name: Option<String>,
}

impl QuantizedAttention {
    /// Create a new quantized attention layer
    ///
    /// # Arguments
    /// * `q_weights` - Query projection weights [d_model, d_model]
    /// * `k_weights` - Key projection weights [d_model, d_model]
    /// * `v_weights` - Value projection weights [d_model, d_model]
    /// * `config` - Attention configuration
    ///
    /// # Panics
    /// Panics if weight dimensions don't match config.d_model
    pub fn new(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        config: AttentionConfig,
    ) -> Self {
        let d_model = config.d_model;
        let n_heads = config.n_heads;

        // Validate weight shapes
        assert_eq!(
            q_weights.shape(),
            &[d_model, d_model],
            "Q weights shape mismatch: expected [{}, {}], got {:?}",
            d_model, d_model, q_weights.shape()
        );
        assert_eq!(
            k_weights.shape(),
            &[d_model, d_model],
            "K weights shape mismatch"
        );
        assert_eq!(
            v_weights.shape(),
            &[d_model, d_model],
            "V weights shape mismatch"
        );

        // Default alpha: 0.5 for all heads (can be overridden via from_calibration)
        let default_alpha = Array1::from_elem(n_heads, 0.5);

        Self {
            softmax_scale: 1.0 / (config.d_head as f32).sqrt(),
            config,
            q_weights,
            k_weights,
            v_weights,
            q_alpha_per_head: default_alpha.clone(),
            k_alpha_per_head: default_alpha.clone(),
            v_alpha_per_head: default_alpha,
            name: None,
        }
    }

    /// Set layer name for debugging
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set per-head alpha values for Q projection
    pub fn with_q_alpha(mut self, alpha: Array1<f32>) -> Self {
        assert_eq!(
            alpha.len(),
            self.config.n_heads,
            "Q alpha length must match n_heads"
        );
        self.q_alpha_per_head = alpha;
        self
    }

    /// Set per-head alpha values for K projection
    pub fn with_k_alpha(mut self, alpha: Array1<f32>) -> Self {
        assert_eq!(
            alpha.len(),
            self.config.n_heads,
            "K alpha length must match n_heads"
        );
        self.k_alpha_per_head = alpha;
        self
    }

    /// Set per-head alpha values for V projection
    pub fn with_v_alpha(mut self, alpha: Array1<f32>) -> Self {
        assert_eq!(
            alpha.len(),
            self.config.n_heads,
            "V alpha length must match n_heads"
        );
        self.v_alpha_per_head = alpha;
        self
    }

    /// Get the attention configuration
    pub fn config(&self) -> &AttentionConfig {
        &self.config
    }

    /// Project input hidden states to Q, K, V with quantization
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch * seq_len, d_model]
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Tuple of (Q, K, V) as QuantizedTensor, each with shape [batch, n_heads, seq_len, d_head]
    pub fn project_qkv(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> (QuantizedTensor, QuantizedTensor, QuantizedTensor) {
        let d_model = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_head = self.config.d_head;

        assert_eq!(
            hidden_states.shape(),
            &[batch_size * seq_len, d_model],
            "Hidden states shape mismatch"
        );

        // Project: [batch*seq, d_model] @ [d_model, d_model] -> [batch*seq, d_model]
        let q_proj = hidden_states.dot(&self.q_weights);
        let k_proj = hidden_states.dot(&self.k_weights);
        let v_proj = hidden_states.dot(&self.v_weights);

        // Reshape to [batch, seq, n_heads, d_head] then transpose to [batch, n_heads, seq, d_head]
        let q_4d = reshape_for_attention(&q_proj, batch_size, seq_len, n_heads, d_head);
        let k_4d = reshape_for_attention(&k_proj, batch_size, seq_len, n_heads, d_head);
        let v_4d = reshape_for_attention(&v_proj, batch_size, seq_len, n_heads, d_head);

        // Quantize each projection
        let q_quant = self.quantize_projection(&q_4d, &self.q_alpha_per_head, self.config.bits_qk, self.config.qk_mode);
        let k_quant = self.quantize_projection(&k_4d, &self.k_alpha_per_head, self.config.bits_qk, self.config.qk_mode);
        let v_quant = self.quantize_projection(&v_4d, &self.v_alpha_per_head, self.config.bits_v, self.config.v_mode);

        (q_quant, k_quant, v_quant)
    }

    /// Quantize a projection tensor with per-head alpha scaling
    fn quantize_projection(
        &self,
        tensor: &Array4<f32>,
        _alpha_per_head: &Array1<f32>,  // Reserved for alpha-based scaling in calibration
        bits: u8,
        mode: QuantizationMode,
    ) -> QuantizedTensor {
        // Compute scales based on mode
        let scales = compute_scales(tensor, mode, bits);

        // For per-head mode with alpha, we could apply alpha-based scaling here
        // For now, use standard quantization (alpha integration is for calibration)
        let quantized = quantize_with_scales(tensor, &scales, bits);

        QuantizedTensor::new(quantized, scales, bits)
    }

    /// Compute attention scores from quantized Q and K
    ///
    /// # Arguments
    /// * `q` - Quantized query tensor [batch, n_heads, seq_q, d_head]
    /// * `k` - Quantized key tensor [batch, n_heads, seq_k, d_head]
    ///
    /// # Returns
    /// ScoreComputationResult with integer scores and scale information
    pub fn compute_scores(
        &self,
        q: &QuantizedTensor,
        k: &QuantizedTensor,
    ) -> ScoreComputationResult {
        let scores_int32 = compute_qk_scores_int32(&q.values, &k.values);

        ScoreComputationResult {
            scores_int32,
            q_scales: q.scales.clone(),
            k_scales: k.scales.clone(),
            softmax_scale: self.softmax_scale,
        }
    }

    /// Forward pass without KV-cache (for prefill or non-autoregressive)
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch * seq_len, d_model]
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// AttentionOutput with pre-softmax scores and quantized K, V for caching
    pub fn forward_prefill(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> AttentionOutput {
        // Project to Q, K, V
        let (q_quant, k_quant, v_quant) = self.project_qkv(hidden_states, batch_size, seq_len);

        // Compute scores
        let score_result = self.compute_scores(&q_quant, &k_quant);

        // Dequantize scores for softmax
        let scores = score_result.dequantize();

        AttentionOutput {
            scores,
            q_quantized: q_quant,
            k_quantized: k_quant,
            v_quantized: v_quant,
        }
    }

    /// Full-precision forward pass for reference/testing
    ///
    /// Computes attention scores without quantization for accuracy comparison.
    pub fn forward_fp32(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array4<f32> {
        let n_heads = self.config.n_heads;
        let d_head = self.config.d_head;

        // Project
        let q_proj = hidden_states.dot(&self.q_weights);
        let k_proj = hidden_states.dot(&self.k_weights);

        // Reshape to [batch, n_heads, seq, d_head]
        let q = reshape_for_attention(&q_proj, batch_size, seq_len, n_heads, d_head);
        let k = reshape_for_attention(&k_proj, batch_size, seq_len, n_heads, d_head);

        // Compute scores: Q @ K^T
        let mut scores = Array4::<f32>::zeros((batch_size, n_heads, seq_len, seq_len));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let mut dot = 0.0f32;
                        for d in 0..d_head {
                            dot += q[[b, h, i, d]] * k[[b, h, j, d]];
                        }
                        scores[[b, h, i, j]] = dot * self.softmax_scale;
                    }
                }
            }
        }

        scores
    }

    /// Compute quantization error between quantized and FP32 scores
    ///
    /// Returns (MSE, max_error, mean_error)
    pub fn compute_score_error(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> (f32, f32, f32) {
        let fp32_scores = self.forward_fp32(hidden_states, batch_size, seq_len);
        let quant_output = self.forward_prefill(hidden_states, batch_size, seq_len);

        let mut sum_sq_error = 0.0f32;
        let mut max_error = 0.0f32;
        let mut sum_error = 0.0f32;
        let mut count = 0usize;

        let (batch, n_heads, seq_q, seq_k) = fp32_scores.dim();
        for b in 0..batch {
            for h in 0..n_heads {
                for i in 0..seq_q {
                    for j in 0..seq_k {
                        let error = (quant_output.scores[[b, h, i, j]] - fp32_scores[[b, h, i, j]]).abs();
                        sum_sq_error += error * error;
                        max_error = max_error.max(error);
                        sum_error += error;
                        count += 1;
                    }
                }
            }
        }

        let mse = sum_sq_error / count as f32;
        let mean_error = sum_error / count as f32;

        (mse, max_error, mean_error)
    }

    /// Create a new KV-cache for this attention layer
    ///
    /// # Arguments
    /// * `batch_size` - Batch size for the cache
    /// * `max_seq_len` - Maximum sequence length to support
    ///
    /// # Returns
    /// Configured KV-cache ready for use with this layer
    pub fn create_kv_cache(&self, batch_size: usize, max_seq_len: usize) -> KVCache {
        let config = KVCacheConfig::new(
            batch_size,
            self.config.n_heads,
            self.config.d_head,
            max_seq_len,
            self.config.bits_qk,
        )
        .with_bits(self.config.bits_qk, self.config.bits_v)
        .with_modes(self.config.qk_mode, self.config.v_mode);

        KVCache::new(config)
    }

    /// Initialize KV-cache from prefill output
    ///
    /// Use this after calling `forward_prefill()` to set up the cache
    /// for subsequent autoregressive decoding.
    ///
    /// # Arguments
    /// * `prefill_output` - Output from `forward_prefill()`
    /// * `max_seq_len` - Maximum total sequence length to support
    ///
    /// # Returns
    /// Initialized KV-cache, or error if configuration mismatches
    pub fn init_kv_cache_from_prefill(
        &self,
        prefill_output: &AttentionOutput,
        max_seq_len: usize,
    ) -> Result<KVCache, CacheError> {
        let (batch, _, _, _) = prefill_output.k_quantized.values.dim();

        let config = KVCacheConfig::new(
            batch,
            self.config.n_heads,
            self.config.d_head,
            max_seq_len,
            self.config.bits_qk,
        )
        .with_bits(self.config.bits_qk, self.config.bits_v)
        .with_modes(self.config.qk_mode, self.config.v_mode);

        KVCache::from_prefill(&prefill_output.k_quantized, &prefill_output.v_quantized, config)
    }

    /// Forward pass for autoregressive decoding with KV-cache
    ///
    /// This is the main method for inference after the initial prefill.
    /// It processes a single new token (or small batch of tokens) and
    /// updates the KV-cache.
    ///
    /// # Arguments
    /// * `hidden_states` - Input for new token(s) [batch * num_new, d_model]
    /// * `batch_size` - Batch size
    /// * `num_new` - Number of new tokens (typically 1 for autoregressive)
    /// * `kv_cache` - Mutable reference to KV-cache
    ///
    /// # Returns
    /// AttentionOutput with scores computed against full cached K sequence
    ///
    /// # Flow
    /// 1. Project new token(s) to Q, K, V
    /// 2. Append new K, V to cache
    /// 3. Compute Q @ (full cached K)^T
    /// 4. Return scores for softmax
    pub fn forward_decode(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        num_new: usize,
        kv_cache: &mut KVCache,
    ) -> Result<DecodeOutput, CacheError> {
        // Project new tokens to Q, K, V
        let (q_new, k_new, v_new) = self.project_qkv(hidden_states, batch_size, num_new);

        // Append new K, V to cache
        kv_cache.append(&k_new, &v_new)?;

        // Get full K from cache (including newly appended)
        let k_cached = kv_cache.get_k_tensor();

        // Compute scores: Q_new @ K_cached^T
        // Q_new: [batch, n_heads, num_new, d_head]
        // K_cached: [batch, n_heads, cached_len, d_head]
        // Scores: [batch, n_heads, num_new, cached_len]
        let scores_int32 = compute_qk_scores_int32(&q_new.values, &k_cached.values);

        // Reconstruct FP32 scores
        let scores = reconstruct_scores_fp32(
            &scores_int32,
            &q_new.scales,
            &k_cached.scales,
            self.softmax_scale,
        );

        Ok(DecodeOutput {
            scores,
            q_quantized: q_new,
            cached_seq_len: kv_cache.current_length(),
        })
    }

    /// Project a single token and get Q, K, V without caching
    ///
    /// Lower-level method for manual cache management.
    pub fn project_single_token(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
    ) -> (QuantizedTensor, QuantizedTensor, QuantizedTensor) {
        self.project_qkv(hidden_states, batch_size, 1)
    }
}

/// Output from decode forward pass
#[derive(Debug)]
pub struct DecodeOutput {
    /// Attention scores [batch, n_heads, num_new, cached_seq_len]
    pub scores: Array4<f32>,
    /// Quantized Q for the new token(s)
    pub q_quantized: QuantizedTensor,
    /// Current total sequence length in cache
    pub cached_seq_len: usize,
}

/// Reshape projection output to attention format
///
/// [batch * seq, d_model] -> [batch, n_heads, seq, d_head]
pub fn reshape_for_attention(
    proj: &Array2<f32>,
    batch_size: usize,
    seq_len: usize,
    n_heads: usize,
    d_head: usize,
) -> Array4<f32> {
    let d_model = n_heads * d_head;
    assert_eq!(proj.shape(), &[batch_size * seq_len, d_model]);

    let mut result = Array4::<f32>::zeros((batch_size, n_heads, seq_len, d_head));

    for b in 0..batch_size {
        for t in 0..seq_len {
            let row_idx = b * seq_len + t;
            for h in 0..n_heads {
                for d in 0..d_head {
                    // proj has shape [batch*seq, n_heads*d_head]
                    // head h's features are at columns [h*d_head, (h+1)*d_head)
                    result[[b, h, t, d]] = proj[[row_idx, h * d_head + d]];
                }
            }
        }
    }

    result
}

// ============================================================================
// Score Computation Functions
// ============================================================================

/// Compute Q @ K^T using 32-bit integer accumulation (SDS-ATTN Section 6)
///
/// For k-bit quantized Q and K:
/// - Q_int: [batch, n_heads, seq_q, d_head] in range [-Q_max, Q_max]
/// - K_int: [batch, n_heads, seq_k, d_head] in range [-Q_max, Q_max]
/// - Output: [batch, n_heads, seq_q, seq_k] as i32
///
/// Accumulation: score[b,h,i,j] = Σ_d Q[b,h,i,d] * K[b,h,j,d]
///
/// # Arguments
/// * `q` - Quantized query tensor [batch, n_heads, seq_q, d_head]
/// * `k` - Quantized key tensor [batch, n_heads, seq_k, d_head]
///
/// # Returns
/// Integer attention scores [batch, n_heads, seq_q, seq_k]
///
/// # Safety
/// Uses 32-bit accumulation which is safe for:
/// - 8-bit quantization: max |score| = Q_max² * d_head = 127² * d_head
/// - For d_head=64: max = 1,032,256 (fits in i32)
/// - For d_head=128: max = 2,064,512 (fits in i32)
pub fn compute_qk_scores_int32(
    q: &Array4<i32>,
    k: &Array4<i32>,
) -> Array4<i32> {
    let (batch, n_heads, seq_q, d_head) = q.dim();
    let seq_k = k.shape()[2];

    // Validate shapes
    assert_eq!(k.shape()[0], batch, "Batch size mismatch");
    assert_eq!(k.shape()[1], n_heads, "Number of heads mismatch");
    assert_eq!(k.shape()[3], d_head, "Head dimension mismatch");

    let mut scores = Array4::<i32>::zeros((batch, n_heads, seq_q, seq_k));

    // Q @ K^T with 32-bit accumulation
    // score[b,h,i,j] = Σ_d Q[b,h,i,d] * K[b,h,j,d]
    // Uses SIMD-accelerated dot product when slices are contiguous
    for b in 0..batch {
        for h in 0..n_heads {
            for i in 0..seq_q {
                let q_row = q.slice(s![b, h, i, ..]);
                // Try to get contiguous slice for SIMD
                let q_slice = q_row.as_slice();

                for j in 0..seq_k {
                    let k_row = k.slice(s![b, h, j, ..]);

                    // Use SIMD dot product if both slices are contiguous
                    let acc = match (q_slice, k_row.as_slice()) {
                        (Some(qs), Some(ks)) => Dispatch::dot_i32(qs, ks),
                        _ => {
                            // Fallback to scalar for non-contiguous arrays
                            let mut sum: i32 = 0;
                            for d in 0..d_head {
                                sum += q_row[d] * k_row[d];
                            }
                            sum
                        }
                    };
                    scores[[b, h, i, j]] = acc;
                }
            }
        }
    }

    scores
}

/// Reconstruct FP32 scores from i32 scores and scales
///
/// Formula: score_fp[b,h,i,j] = score_i32[b,h,i,j] * s_q[h,i] * s_k[h,j] * softmax_scale
///
/// # Arguments
/// * `scores_i32` - Integer scores [batch, n_heads, seq_q, seq_k]
/// * `q_scales` - Scale factors for Q
/// * `k_scales` - Scale factors for K
/// * `softmax_scale` - Temperature scaling (typically 1/sqrt(d_head))
///
/// # Returns
/// FP32 scores ready for softmax [batch, n_heads, seq_q, seq_k]
pub fn reconstruct_scores_fp32(
    scores_i32: &Array4<i32>,
    q_scales: &ScaleInfo,
    k_scales: &ScaleInfo,
    softmax_scale: f32,
) -> Array4<f32> {
    let (batch, n_heads, seq_q, seq_k) = scores_i32.dim();
    let mut scores_fp = Array4::<f32>::zeros((batch, n_heads, seq_q, seq_k));

    for b in 0..batch {
        for h in 0..n_heads {
            for i in 0..seq_q {
                let s_q = q_scales.get_scale(h, i);
                for j in 0..seq_k {
                    let s_k = k_scales.get_scale(h, j);
                    // Reconstruct: score_fp = score_i32 * s_q * s_k * softmax_scale
                    scores_fp[[b, h, i, j]] =
                        scores_i32[[b, h, i, j]] as f32 * s_q * s_k * softmax_scale;
                }
            }
        }
    }

    scores_fp
}

/// Compute per-head scales from a 4D tensor
///
/// For each head h: s_h = max|Z[:,:,h,:]| / Q_max
pub fn compute_per_head_scales(
    tensor: &Array4<f32>,
    bits: u8,
) -> ScaleInfo {
    let q_max = (1i32 << (bits - 1)) - 1;
    let q_max_f = q_max as f32;
    let n_heads = tensor.shape()[1];

    let mut scales = Array1::<f32>::zeros(n_heads);

    for h in 0..n_heads {
        let head_slice = tensor.slice(s![.., h, .., ..]);
        let max_abs = head_slice
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        scales[h] = max_abs / q_max_f;
    }

    ScaleInfo::PerHead(scales)
}

/// Compute per-token scales from a 4D tensor
///
/// For each token t: s_t = max|Z[:,:,t,:]| / Q_max
pub fn compute_per_token_scales(
    tensor: &Array4<f32>,
    bits: u8,
) -> ScaleInfo {
    let q_max = (1i32 << (bits - 1)) - 1;
    let q_max_f = q_max as f32;
    let seq_len = tensor.shape()[2];

    let mut scales = Array1::<f32>::zeros(seq_len);

    for t in 0..seq_len {
        let token_slice = tensor.slice(s![.., .., t, ..]);
        let max_abs = token_slice
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        scales[t] = max_abs / q_max_f;
    }

    ScaleInfo::PerToken(scales)
}

/// Compute global scale from a 4D tensor
///
/// s = max|Z| / Q_max
pub fn compute_global_scale(
    tensor: &Array4<f32>,
    bits: u8,
) -> ScaleInfo {
    let q_max = (1i32 << (bits - 1)) - 1;
    let q_max_f = q_max as f32;

    let max_abs = tensor
        .iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);

    ScaleInfo::Global(max_abs / q_max_f)
}

/// Compute scales based on quantization mode
pub fn compute_scales(
    tensor: &Array4<f32>,
    mode: QuantizationMode,
    bits: u8,
) -> ScaleInfo {
    match mode {
        QuantizationMode::Global => compute_global_scale(tensor, bits),
        QuantizationMode::PerHead => compute_per_head_scales(tensor, bits),
        QuantizationMode::PerToken => compute_per_token_scales(tensor, bits),
        QuantizationMode::PerHeadPerToken => {
            // Combined per-head and per-token
            let n_heads = tensor.shape()[1];
            let seq_len = tensor.shape()[2];
            let q_max = (1i32 << (bits - 1)) - 1;
            let q_max_f = q_max as f32;

            let mut scales = Array2::<f32>::zeros((n_heads, seq_len));

            for h in 0..n_heads {
                for t in 0..seq_len {
                    let slice = tensor.slice(s![.., h, t, ..]);
                    let max_abs = slice
                        .iter()
                        .map(|x| x.abs())
                        .fold(0.0f32, f32::max);
                    scales[[h, t]] = max_abs / q_max_f;
                }
            }

            ScaleInfo::PerHeadPerToken(scales)
        }
    }
}

/// Quantize a 4D tensor using the provided scales
pub fn quantize_with_scales(
    tensor: &Array4<f32>,
    scales: &ScaleInfo,
    bits: u8,
) -> Array4<i32> {
    let q_max = (1i32 << (bits - 1)) - 1;
    let (batch, n_heads, seq_len, d_head) = tensor.dim();
    let mut quantized = Array4::<i32>::zeros((batch, n_heads, seq_len, d_head));

    for b in 0..batch {
        for h in 0..n_heads {
            for t in 0..seq_len {
                let scale = scales.get_scale(h, t);
                let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for d in 0..d_head {
                    let scaled = tensor[[b, h, t, d]] * inv_scale;
                    let rounded = scaled.round() as i32;
                    quantized[[b, h, t, d]] = rounded.clamp(-q_max, q_max);
                }
            }
        }
    }

    quantized
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    #[test]
    fn test_attention_config_new() {
        let config = AttentionConfig::new(768, 12, 8, 8);
        assert_eq!(config.d_model, 768);
        assert_eq!(config.n_heads, 12);
        assert_eq!(config.d_head, 64);
        assert_eq!(config.bits_qk, 8);
        assert_eq!(config.bits_v, 8);
    }

    #[test]
    #[should_panic(expected = "d_model (768) must be divisible by n_heads (7)")]
    fn test_attention_config_invalid() {
        AttentionConfig::new(768, 7, 8, 8);
    }

    #[test]
    fn test_attention_config_gpt2_small() {
        let config = AttentionConfig::gpt2_small(8, 8);
        assert_eq!(config.d_model, 768);
        assert_eq!(config.n_heads, 12);
        assert_eq!(config.d_head, 64);
    }

    #[test]
    fn test_compute_qk_scores_int32_basic() {
        // Simple case: batch=1, heads=1, seq=2, d_head=4
        let q = Array4::from_shape_vec(
            (1, 1, 2, 4),
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        ).unwrap();
        let k = Array4::from_shape_vec(
            (1, 1, 2, 4),
            vec![1, 1, 1, 1, 2, 2, 2, 2],
        ).unwrap();

        let scores = compute_qk_scores_int32(&q, &k);

        // score[0,0,0,0] = 1*1 + 2*1 + 3*1 + 4*1 = 10
        // score[0,0,0,1] = 1*2 + 2*2 + 3*2 + 4*2 = 20
        // score[0,0,1,0] = 5*1 + 6*1 + 7*1 + 8*1 = 26
        // score[0,0,1,1] = 5*2 + 6*2 + 7*2 + 8*2 = 52
        assert_eq!(scores[[0, 0, 0, 0]], 10);
        assert_eq!(scores[[0, 0, 0, 1]], 20);
        assert_eq!(scores[[0, 0, 1, 0]], 26);
        assert_eq!(scores[[0, 0, 1, 1]], 52);
    }

    #[test]
    fn test_compute_qk_scores_multi_head() {
        // batch=1, heads=2, seq=2, d_head=2
        let q = Array4::from_shape_vec(
            (1, 2, 2, 2),
            vec![
                // head 0
                1, 2, 3, 4,
                // head 1
                5, 6, 7, 8,
            ],
        ).unwrap();
        let k = Array4::from_shape_vec(
            (1, 2, 2, 2),
            vec![
                // head 0
                1, 0, 0, 1,
                // head 1
                1, 1, 2, 2,
            ],
        ).unwrap();

        let scores = compute_qk_scores_int32(&q, &k);

        // head 0: score[0,0,0,0] = 1*1 + 2*0 = 1
        // head 0: score[0,0,0,1] = 1*0 + 2*1 = 2
        // head 1: score[0,1,0,0] = 5*1 + 6*1 = 11
        // head 1: score[0,1,0,1] = 5*2 + 6*2 = 22
        assert_eq!(scores[[0, 0, 0, 0]], 1);
        assert_eq!(scores[[0, 0, 0, 1]], 2);
        assert_eq!(scores[[0, 1, 0, 0]], 11);
        assert_eq!(scores[[0, 1, 0, 1]], 22);
    }

    #[test]
    fn test_reconstruct_scores_global_scale() {
        let scores_i32 = Array4::from_shape_vec(
            (1, 1, 2, 2),
            vec![10, 20, 30, 40],
        ).unwrap();

        let q_scales = ScaleInfo::Global(0.1);
        let k_scales = ScaleInfo::Global(0.2);
        let softmax_scale = 1.0;

        let scores_fp = reconstruct_scores_fp32(&scores_i32, &q_scales, &k_scales, softmax_scale);

        // score_fp = score_i32 * 0.1 * 0.2 * 1.0 = score_i32 * 0.02
        assert!((scores_fp[[0, 0, 0, 0]] - 0.2).abs() < 1e-6);
        assert!((scores_fp[[0, 0, 0, 1]] - 0.4).abs() < 1e-6);
        assert!((scores_fp[[0, 0, 1, 0]] - 0.6).abs() < 1e-6);
        assert!((scores_fp[[0, 0, 1, 1]] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_reconstruct_scores_per_head() {
        let scores_i32 = Array4::from_shape_vec(
            (1, 2, 1, 1),
            vec![100, 200],
        ).unwrap();

        let q_scales = ScaleInfo::PerHead(Array1::from_vec(vec![0.1, 0.2]));
        let k_scales = ScaleInfo::PerHead(Array1::from_vec(vec![0.5, 0.5]));
        let softmax_scale = 1.0;

        let scores_fp = reconstruct_scores_fp32(&scores_i32, &q_scales, &k_scales, softmax_scale);

        // head 0: 100 * 0.1 * 0.5 = 5.0
        // head 1: 200 * 0.2 * 0.5 = 20.0
        assert!((scores_fp[[0, 0, 0, 0]] - 5.0).abs() < 1e-6);
        assert!((scores_fp[[0, 1, 0, 0]] - 20.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_per_head_scales() {
        let tensor = Array4::from_shape_vec(
            (1, 2, 2, 2),
            vec![
                // head 0: max = 4.0
                1.0, 2.0, 3.0, 4.0,
                // head 1: max = 8.0
                5.0, 6.0, 7.0, 8.0,
            ],
        ).unwrap();

        let scales = compute_per_head_scales(&tensor, 8);
        let q_max = 127.0;

        if let ScaleInfo::PerHead(s) = scales {
            assert!((s[0] - 4.0 / q_max).abs() < 1e-6);
            assert!((s[1] - 8.0 / q_max).abs() < 1e-6);
        } else {
            panic!("Expected PerHead scales");
        }
    }

    #[test]
    fn test_compute_per_token_scales() {
        let tensor = Array4::from_shape_vec(
            (1, 1, 2, 4),
            vec![
                // token 0: max = 4.0
                1.0, 2.0, 3.0, 4.0,
                // token 1: max = 8.0
                5.0, 6.0, 7.0, 8.0,
            ],
        ).unwrap();

        let scales = compute_per_token_scales(&tensor, 8);
        let q_max = 127.0;

        if let ScaleInfo::PerToken(s) = scales {
            assert!((s[0] - 4.0 / q_max).abs() < 1e-6);
            assert!((s[1] - 8.0 / q_max).abs() < 1e-6);
        } else {
            panic!("Expected PerToken scales");
        }
    }

    #[test]
    fn test_quantize_with_global_scale() {
        let tensor = Array4::from_shape_vec(
            (1, 1, 1, 4),
            vec![0.0, 0.5, 1.0, -1.0],
        ).unwrap();

        let scale = ScaleInfo::Global(1.0 / 127.0);
        let quantized = quantize_with_scales(&tensor, &scale, 8);

        // 0.0 * 127 = 0
        // 0.5 * 127 = 63.5 -> 64
        // 1.0 * 127 = 127
        // -1.0 * 127 = -127
        assert_eq!(quantized[[0, 0, 0, 0]], 0);
        assert_eq!(quantized[[0, 0, 0, 1]], 64); // rounded
        assert_eq!(quantized[[0, 0, 0, 2]], 127);
        assert_eq!(quantized[[0, 0, 0, 3]], -127);
    }

    #[test]
    fn test_quantized_tensor_dequantize() {
        let values = Array4::from_shape_vec(
            (1, 1, 1, 4),
            vec![0, 64, 127, -127],
        ).unwrap();

        let scale = ScaleInfo::Global(1.0 / 127.0);
        let qt = QuantizedTensor::new(values, scale, 8);
        let dequantized = qt.dequantize();

        assert!((dequantized[[0, 0, 0, 0]] - 0.0).abs() < 1e-6);
        assert!((dequantized[[0, 0, 0, 1]] - 64.0 / 127.0).abs() < 1e-6);
        assert!((dequantized[[0, 0, 0, 2]] - 1.0).abs() < 1e-6);
        assert!((dequantized[[0, 0, 0, 3]] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_score_computation_roundtrip() {
        // Test full roundtrip: FP32 -> quantize -> score -> dequantize
        let batch = 1;
        let n_heads = 2;
        let seq_len = 4;
        let d_head = 8;
        let bits = 8;

        // Create random-ish Q and K
        let mut q_fp = Array4::<f32>::zeros((batch, n_heads, seq_len, d_head));
        let mut k_fp = Array4::<f32>::zeros((batch, n_heads, seq_len, d_head));

        for b in 0..batch {
            for h in 0..n_heads {
                for t in 0..seq_len {
                    for d in 0..d_head {
                        q_fp[[b, h, t, d]] = ((b + h + t + d) as f32 * 0.1) - 0.5;
                        k_fp[[b, h, t, d]] = ((b * h + t * d) as f32 * 0.05) - 0.2;
                    }
                }
            }
        }

        // Compute FP32 reference scores
        let softmax_scale = 1.0 / (d_head as f32).sqrt();
        let mut scores_ref = Array4::<f32>::zeros((batch, n_heads, seq_len, seq_len));
        for b in 0..batch {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let mut dot = 0.0f32;
                        for d in 0..d_head {
                            dot += q_fp[[b, h, i, d]] * k_fp[[b, h, j, d]];
                        }
                        scores_ref[[b, h, i, j]] = dot * softmax_scale;
                    }
                }
            }
        }

        // Quantize Q and K
        let q_scales = compute_per_head_scales(&q_fp, bits);
        let k_scales = compute_per_head_scales(&k_fp, bits);
        let q_int = quantize_with_scales(&q_fp, &q_scales, bits);
        let k_int = quantize_with_scales(&k_fp, &k_scales, bits);

        // Compute quantized scores
        let scores_int = compute_qk_scores_int32(&q_int, &k_int);
        let scores_quant = reconstruct_scores_fp32(&scores_int, &q_scales, &k_scales, softmax_scale);

        // Check that quantized scores are close to reference
        let mut max_error = 0.0f32;
        for b in 0..batch {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let error = (scores_quant[[b, h, i, j]] - scores_ref[[b, h, i, j]]).abs();
                        max_error = max_error.max(error);
                    }
                }
            }
        }

        // With 8-bit quantization, error should be small
        assert!(
            max_error < 0.1,
            "Max score error {} exceeds threshold",
            max_error
        );
    }

    // ========================================================================
    // Phase 2: QuantizedAttention Tests
    // ========================================================================

    #[test]
    fn test_quantized_attention_new() {
        let d_model = 64;
        let n_heads = 2;
        let d_head = d_model / n_heads;

        // Create small weight matrices
        let q_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let k_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let v_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        assert_eq!(attn.config.d_model, d_model);
        assert_eq!(attn.config.n_heads, n_heads);
        assert_eq!(attn.config.d_head, d_head);
        assert!((attn.softmax_scale - 1.0 / (d_head as f32).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn test_quantized_attention_builders() {
        let d_model = 64;
        let n_heads = 2;

        let q_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let k_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let v_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let custom_alpha = Array1::from_vec(vec![0.3, 0.7]);

        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config)
            .with_name("layer.0.attn")
            .with_q_alpha(custom_alpha.clone())
            .with_k_alpha(custom_alpha.clone());

        assert_eq!(attn.name, Some("layer.0.attn".to_string()));
        assert!((attn.q_alpha_per_head[0] - 0.3).abs() < 1e-6);
        assert!((attn.q_alpha_per_head[1] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn test_quantized_attention_project_qkv() {
        let d_model = 64;
        let n_heads = 2;
        let d_head = d_model / n_heads;
        let batch_size = 1;
        let seq_len = 4;

        // Identity-like projections for easier verification
        let mut q_weights = Array2::<f32>::zeros((d_model, d_model));
        let mut k_weights = Array2::<f32>::zeros((d_model, d_model));
        let mut v_weights = Array2::<f32>::zeros((d_model, d_model));
        for i in 0..d_model {
            q_weights[[i, i]] = 1.0;
            k_weights[[i, i]] = 1.0;
            v_weights[[i, i]] = 1.0;
        }

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        // Create input: [batch*seq, d_model]
        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| (t * d_model + d) as f32 * 0.01,
        );

        let (q, k, v) = attn.project_qkv(&hidden_states, batch_size, seq_len);

        // Check output shapes
        assert_eq!(q.values.shape(), &[batch_size, n_heads, seq_len, d_head]);
        assert_eq!(k.values.shape(), &[batch_size, n_heads, seq_len, d_head]);
        assert_eq!(v.values.shape(), &[batch_size, n_heads, seq_len, d_head]);
        assert_eq!(q.bits, 8);
        assert_eq!(k.bits, 8);
        assert_eq!(v.bits, 8);
    }

    #[test]
    fn test_quantized_attention_forward_prefill() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let seq_len = 4;

        // Random-ish weights
        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        let output = attn.forward_prefill(&hidden_states, batch_size, seq_len);

        // Check output shapes
        assert_eq!(output.scores.shape(), &[batch_size, n_heads, seq_len, seq_len]);
        assert_eq!(output.q_quantized.values.shape(), &[batch_size, n_heads, seq_len, d_model / n_heads]);
        assert_eq!(output.k_quantized.values.shape(), &[batch_size, n_heads, seq_len, d_model / n_heads]);
        assert_eq!(output.v_quantized.values.shape(), &[batch_size, n_heads, seq_len, d_model / n_heads]);

        // Scores should be finite
        assert!(output.scores.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_quantized_attention_forward_fp32() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let seq_len = 4;

        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        let scores_fp32 = attn.forward_fp32(&hidden_states, batch_size, seq_len);

        // Check output shape
        assert_eq!(scores_fp32.shape(), &[batch_size, n_heads, seq_len, seq_len]);

        // Scores should be finite
        assert!(scores_fp32.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_quantized_attention_score_error() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let seq_len = 4;

        // Use simple weights for predictable error
        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| if i == j { 0.5 } else { 0.0 },
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| if i == j { 0.5 } else { 0.0 },
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| if i == j { 0.5 } else { 0.0 },
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        let (mse, max_error, mean_error) = attn.compute_score_error(&hidden_states, batch_size, seq_len);

        // With 8-bit quantization, errors should be bounded
        assert!(mse.is_finite(), "MSE should be finite");
        assert!(max_error.is_finite(), "Max error should be finite");
        assert!(mean_error.is_finite(), "Mean error should be finite");
        assert!(mse >= 0.0, "MSE should be non-negative");
        assert!(max_error >= 0.0, "Max error should be non-negative");
        assert!(mean_error >= 0.0, "Mean error should be non-negative");

        // For 8-bit with these inputs, error should be small
        assert!(max_error < 1.0, "Max error {} too large for 8-bit", max_error);
    }

    #[test]
    fn test_quantized_attention_quantized_vs_fp32_accuracy() {
        let d_model = 128;
        let n_heads = 4;
        let batch_size = 2;
        let seq_len = 8;

        // Create realistic-ish weights
        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| {
                let scale = 0.02 / (d_model as f32).sqrt();
                ((i * 7 + j * 11) % 100) as f32 * scale - (50.0 * scale)
            },
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| {
                let scale = 0.02 / (d_model as f32).sqrt();
                ((i * 13 + j * 17) % 100) as f32 * scale - (50.0 * scale)
            },
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| {
                let scale = 0.02 / (d_model as f32).sqrt();
                ((i * 19 + j * 23) % 100) as f32 * scale - (50.0 * scale)
            },
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| {
                let scale = 1.0 / (d_model as f32).sqrt();
                ((t * 3 + d * 5) % 100) as f32 * scale - (50.0 * scale)
            },
        );

        // Get both quantized and FP32 scores
        let quant_output = attn.forward_prefill(&hidden_states, batch_size, seq_len);
        let fp32_scores = attn.forward_fp32(&hidden_states, batch_size, seq_len);

        // Compare scores
        let mut max_abs_error = 0.0f32;
        let mut sum_sq_error = 0.0f32;
        let mut count = 0;

        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let q_score = quant_output.scores[[b, h, i, j]];
                        let fp_score = fp32_scores[[b, h, i, j]];
                        let error = (q_score - fp_score).abs();
                        max_abs_error = max_abs_error.max(error);
                        sum_sq_error += error * error;
                        count += 1;
                    }
                }
            }
        }

        let mse = sum_sq_error / count as f32;

        // With 8-bit quantization, we expect reasonable accuracy
        // Max error should be bounded, MSE should be small
        assert!(
            mse < 0.5,
            "MSE {} too large for 8-bit quantization",
            mse
        );
        assert!(
            max_abs_error < 2.0,
            "Max absolute error {} too large",
            max_abs_error
        );
    }

    // ========================================================================
    // Phase 3: KV-Cache Integration Tests
    // ========================================================================

    #[test]
    fn test_create_kv_cache() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let max_seq_len = 128;

        let q_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let k_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;
        let v_weights = Array2::<f32>::ones((d_model, d_model)) * 0.1;

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let cache = attn.create_kv_cache(batch_size, max_seq_len);
        assert_eq!(cache.current_length(), 0);
        assert_eq!(cache.max_length(), max_seq_len);
    }

    #[test]
    fn test_init_kv_cache_from_prefill() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let seq_len = 10;
        let max_seq_len = 128;

        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        let hidden_states = Array2::<f32>::from_shape_fn(
            (batch_size * seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        // Run prefill
        let prefill_output = attn.forward_prefill(&hidden_states, batch_size, seq_len);

        // Initialize cache from prefill
        let cache = attn.init_kv_cache_from_prefill(&prefill_output, max_seq_len).unwrap();

        assert_eq!(cache.current_length(), seq_len);
        assert_eq!(cache.remaining_capacity(), max_seq_len - seq_len);
    }

    #[test]
    fn test_forward_decode_basic() {
        let d_model = 64;
        let n_heads = 2;
        let d_head = d_model / n_heads;
        let batch_size = 1;
        let prefill_len = 5;
        let max_seq_len = 128;

        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        // Prefill
        let prefill_input = Array2::<f32>::from_shape_fn(
            (batch_size * prefill_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );
        let prefill_output = attn.forward_prefill(&prefill_input, batch_size, prefill_len);
        let mut cache = attn.init_kv_cache_from_prefill(&prefill_output, max_seq_len).unwrap();

        // Decode single token
        let decode_input = Array2::<f32>::from_shape_fn(
            (batch_size * 1, d_model),
            |(_, d)| d as f32 * 0.02,
        );
        let decode_output = attn.forward_decode(&decode_input, batch_size, 1, &mut cache).unwrap();

        // Check output shapes
        // Q_new: [batch, n_heads, 1, d_head]
        // K_cached: [batch, n_heads, prefill_len + 1, d_head]
        // Scores: [batch, n_heads, 1, prefill_len + 1]
        assert_eq!(decode_output.scores.shape(), &[batch_size, n_heads, 1, prefill_len + 1]);
        assert_eq!(decode_output.q_quantized.values.shape(), &[batch_size, n_heads, 1, d_head]);
        assert_eq!(decode_output.cached_seq_len, prefill_len + 1);
        assert!(decode_output.scores.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_forward_decode_multiple_steps() {
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let prefill_len = 5;
        let decode_steps = 10;
        let max_seq_len = 128;

        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        // Prefill
        let prefill_input = Array2::<f32>::from_shape_fn(
            (batch_size * prefill_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );
        let prefill_output = attn.forward_prefill(&prefill_input, batch_size, prefill_len);
        let mut cache = attn.init_kv_cache_from_prefill(&prefill_output, max_seq_len).unwrap();

        // Multiple decode steps
        for step in 0..decode_steps {
            let decode_input = Array2::<f32>::from_shape_fn(
                (batch_size * 1, d_model),
                |(_, d)| (d as f32 + step as f32) * 0.01,
            );

            let output = attn.forward_decode(&decode_input, batch_size, 1, &mut cache).unwrap();

            // Scores should attend to all cached tokens
            let expected_cache_len = prefill_len + step + 1;
            assert_eq!(output.cached_seq_len, expected_cache_len);
            assert_eq!(output.scores.shape()[3], expected_cache_len);
        }

        assert_eq!(cache.current_length(), prefill_len + decode_steps);
    }

    #[test]
    fn test_prefill_decode_consistency() {
        // Test that scores for cached positions remain consistent
        let d_model = 64;
        let n_heads = 2;
        let batch_size = 1;
        let prefill_len = 5;
        let max_seq_len = 128;

        let q_weights = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| if i == j { 0.5 } else { 0.0 },
        );
        let k_weights = q_weights.clone();
        let v_weights = q_weights.clone();

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let attn = QuantizedAttention::new(q_weights, k_weights, v_weights, config);

        // Create consistent input
        let full_input = Array2::<f32>::from_shape_fn(
            (batch_size * (prefill_len + 1), d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        // Run full prefill for reference
        let full_output = attn.forward_prefill(&full_input, batch_size, prefill_len + 1);

        // Now run prefill + decode separately
        let prefill_input = full_input.slice(s![0..prefill_len, ..]).to_owned();
        let decode_input = full_input.slice(s![prefill_len..prefill_len+1, ..]).to_owned();

        let prefill_output = attn.forward_prefill(&prefill_input, batch_size, prefill_len);
        let mut cache = attn.init_kv_cache_from_prefill(&prefill_output, max_seq_len).unwrap();
        let decode_output = attn.forward_decode(&decode_input, batch_size, 1, &mut cache).unwrap();

        // The last row of full_output.scores should match decode_output.scores
        // (scores for the last query token against all keys)
        let full_last_row = full_output.scores.slice(s![0, .., prefill_len, ..]);
        let decode_scores = decode_output.scores.slice(s![0, .., 0, ..]);

        // Compare scores (allowing for some quantization variance)
        let mut max_diff = 0.0f32;
        for h in 0..n_heads {
            for j in 0..prefill_len + 1 {
                let diff = (full_last_row[[h, j]] - decode_scores[[h, j]]).abs();
                max_diff = max_diff.max(diff);
            }
        }

        // The scores should be very similar (some difference due to different scale computation)
        assert!(
            max_diff < 1.0,
            "Prefill-decode consistency error too large: {}",
            max_diff
        );
    }
}

// ============================================================================
// QKNorm (Per-head Q/K Normalization)
// ============================================================================

/// Per-head Q/K normalization (Gemma 4 style).
/// Applies RMSNorm independently to each query and key head vector.
///
/// Formula: output = weight * (x / sqrt(mean(x^2) + eps))
#[derive(Debug, Clone)]
pub struct QKNorm {
    /// Weight for query normalization, shape [head_dim]
    pub q_weight: Array1<f32>,
    /// Weight for key normalization, shape [head_dim]
    pub k_weight: Array1<f32>,
    /// Epsilon to prevent division by zero
    pub eps: f32,
}

impl QKNorm {
    /// Create a new QKNorm layer
    ///
    /// # Arguments
    /// * `q_weight` - Query normalization weights [head_dim]
    /// * `k_weight` - Key normalization weights [head_dim]
    /// * `eps` - Epsilon for numerical stability
    pub fn new(q_weight: Array1<f32>, k_weight: Array1<f32>, eps: f32) -> Self {
        assert_eq!(
            q_weight.len(),
            k_weight.len(),
            "Q and K weights must have the same dimension"
        );

        Self {
            q_weight,
            k_weight,
            eps,
        }
    }

    /// Apply RMSNorm to a query head vector
    ///
    /// Formula: output = weight * (x / sqrt(mean(x^2) + eps))
    ///
    /// # Arguments
    /// * `head` - Query head vector [head_dim]
    ///
    /// # Returns
    /// Normalized query head vector [head_dim]
    pub fn norm_q(&self, head: &Array1<f32>) -> Array1<f32> {
        self.rms_norm(head, &self.q_weight)
    }

    /// Apply RMSNorm to a key head vector
    ///
    /// Formula: output = weight * (x / sqrt(mean(x^2) + eps))
    ///
    /// # Arguments
    /// * `head` - Key head vector [head_dim]
    ///
    /// # Returns
    /// Normalized key head vector [head_dim]
    pub fn norm_k(&self, head: &Array1<f32>) -> Array1<f32> {
        self.rms_norm(head, &self.k_weight)
    }

    /// Internal RMSNorm implementation
    fn rms_norm(&self, input: &Array1<f32>, weight: &Array1<f32>) -> Array1<f32> {
        assert_eq!(
            input.len(),
            weight.len(),
            "Input and weight dimensions must match"
        );

        // Compute mean of squared values
        let mean_sq: f32 = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;

        // RMS normalization: x / sqrt(mean(x^2) + eps)
        let rms = (mean_sq + self.eps).sqrt();

        // Apply weight scaling: weight * normalized
        let mut result = Array1::zeros(input.len());
        for i in 0..input.len() {
            result[i] = weight[i] * (input[i] / rms);
        }

        result
    }
}

// ============================================================================
// Ternary Attention Layer
// ============================================================================

/// Configuration for ternary attention layer
#[derive(Debug, Clone)]
pub struct TernaryAttentionConfig {
    /// Model dimension (d_model)
    pub d_model: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Number of KV heads for GQA (defaults to n_heads for MHA)
    pub n_kv_heads: usize,
    /// Dimension per head (typically d_model / n_heads)
    pub d_head: usize,
    /// Ternary quantization method for weights
    pub ternary_method: TernaryMethod,
    /// RoPE configuration (None for learned positions)
    pub rope_config: Option<crate::rope::RoPEConfig>,
}

impl TernaryAttentionConfig {
    /// Create a new ternary attention configuration
    ///
    /// Defaults to MHA (n_kv_heads == n_heads). Use `with_kv_heads()` for GQA.
    pub fn new(d_model: usize, n_heads: usize) -> Self {
        assert!(
            d_model.is_multiple_of(n_heads),
            "d_model ({}) must be divisible by n_heads ({})",
            d_model,
            n_heads
        );
        Self {
            d_model,
            n_heads,
            n_kv_heads: n_heads, // Default to MHA
            d_head: d_model / n_heads,
            ternary_method: TernaryMethod::TernaryA,
            rope_config: None,
        }
    }

    /// Create configuration for GPT-2 Small (768 dim, 12 heads)
    pub fn gpt2_small() -> Self {
        Self::new(768, 12)
    }

    /// Create configuration for GPT-2 Medium (1024 dim, 16 heads)
    pub fn gpt2_medium() -> Self {
        Self::new(1024, 16)
    }

    /// Set ternary quantization method
    pub fn with_method(mut self, method: TernaryMethod) -> Self {
        self.ternary_method = method;
        self
    }

    /// Set number of KV heads for Grouped Query Attention (GQA)
    ///
    /// # Arguments
    /// * `n_kv_heads` - Number of key-value heads (must divide n_heads evenly)
    ///
    /// # Panics
    /// Panics if n_kv_heads doesn't divide n_heads evenly or exceeds n_heads
    pub fn with_kv_heads(mut self, n_kv_heads: usize) -> Self {
        assert!(
            n_kv_heads <= self.n_heads,
            "n_kv_heads ({}) cannot exceed n_heads ({})",
            n_kv_heads,
            self.n_heads
        );
        assert!(
            self.n_heads.is_multiple_of(n_kv_heads),
            "n_heads ({}) must divide evenly by n_kv_heads ({})",
            self.n_heads,
            n_kv_heads
        );
        self.n_kv_heads = n_kv_heads;
        self
    }

    /// Set RoPE configuration
    pub fn with_rope(mut self, rope_config: crate::rope::RoPEConfig) -> Self {
        self.rope_config = Some(rope_config);
        self
    }

    /// Get number of KV groups (n_heads / n_kv_heads)
    ///
    /// Each KV head serves this many query heads.
    pub fn n_kv_groups(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Check if this is GQA configuration (n_kv_heads < n_heads)
    pub fn is_gqa(&self) -> bool {
        self.n_kv_heads < self.n_heads
    }

    /// Get Q weight shape [d_model, d_model]
    pub fn q_weight_shape(&self) -> (usize, usize) {
        (self.d_model, self.d_model)
    }

    /// Get K weight shape [d_model, n_kv_heads * d_head]
    pub fn k_weight_shape(&self) -> (usize, usize) {
        (self.d_model, self.n_kv_heads * self.d_head)
    }

    /// Get V weight shape [d_model, n_kv_heads * d_head]
    pub fn v_weight_shape(&self) -> (usize, usize) {
        (self.d_model, self.n_kv_heads * self.d_head)
    }

    /// Get O weight shape [d_model, d_model]
    pub fn o_weight_shape(&self) -> (usize, usize) {
        (self.d_model, self.d_model)
    }

    /// Get KV memory reduction ratio compared to MHA
    ///
    /// Returns n_kv_heads / n_heads (e.g., 0.25 for 4:16 ratio)
    pub fn kv_memory_reduction_ratio(&self) -> f32 {
        self.n_kv_heads as f32 / self.n_heads as f32
    }
}

/// Ternary multi-head attention layer
///
/// Uses ternary weights for Q/K/V projections with INT8 activations.
///
/// # Architecture (per SDS-ADD §5)
/// - Projections: TernaryLinear (ternary weights, INT8 activations)
/// - Score computation: QK^T with INT32 accumulation
/// - Softmax: FP32 (boundary operation)
/// - Output projection: TernaryLinear
///
/// # Memory Efficiency
/// - Q/K/V weights: 2 bits/param (16x compression vs FP32)
/// - Activation cache: INT8 (4x compression vs FP32)
///
/// # Example
/// ```no_run
/// use sds_quantization::attention::{TernaryAttention, TernaryAttentionConfig};
/// use ndarray::Array2;
///
/// let config = TernaryAttentionConfig::gpt2_small();
/// let q_weights = Array2::zeros((768, 768));
/// let k_weights = Array2::zeros((768, 768));
/// let v_weights = Array2::zeros((768, 768));
/// let o_weights = Array2::zeros((768, 768));
///
/// let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);
///
/// let hidden = Array2::zeros((32, 768)); // [batch*seq, d_model]
/// let output = attn.forward(&hidden, 4, 8); // batch=4, seq=8
/// ```
#[derive(Debug, Clone)]
pub struct TernaryAttention {
    /// Configuration
    config: TernaryAttentionConfig,

    /// Q projection [d_model, d_model]
    q_proj: TernaryLinear,
    /// K projection [d_model, d_model]
    k_proj: TernaryLinear,
    /// V projection [d_model, d_model]
    v_proj: TernaryLinear,
    /// Output projection [d_model, d_model]
    o_proj: TernaryLinear,

    /// Softmax temperature (1/sqrt(d_head))
    softmax_scale: f32,

    /// Sliding window size for local attention (None = global attention)
    sliding_window: Option<usize>,

    /// QKNorm for per-head Q/K normalization (None = no normalization)
    qk_norm: Option<QKNorm>,

    /// Layer name for debugging
    name: Option<String>,
}

impl TernaryAttention {
    /// Create a new ternary attention layer from FP32 weights
    ///
    /// # Arguments
    /// * `q_weights` - Query projection weights [d_model, d_model]
    /// * `k_weights` - Key projection weights [d_model, d_model]
    /// * `v_weights` - Value projection weights [d_model, d_model]
    /// * `o_weights` - Output projection weights [d_model, d_model]
    /// * `config` - Attention configuration
    pub fn new(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        o_weights: Array2<f32>,
        config: TernaryAttentionConfig,
    ) -> Self {
        let d_model = config.d_model;
        let method = config.ternary_method;

        // Validate weight shapes
        assert_eq!(
            q_weights.shape(),
            &[d_model, d_model],
            "Q weights shape mismatch"
        );
        assert_eq!(
            k_weights.shape(),
            &[d_model, d_model],
            "K weights shape mismatch"
        );
        assert_eq!(
            v_weights.shape(),
            &[d_model, d_model],
            "V weights shape mismatch"
        );
        assert_eq!(
            o_weights.shape(),
            &[d_model, d_model],
            "O weights shape mismatch"
        );

        Self {
            softmax_scale: 1.0 / (config.d_head as f32).sqrt(),
            q_proj: TernaryLinear::from_fp32(q_weights, method, Some("q_proj".to_string())),
            k_proj: TernaryLinear::from_fp32(k_weights, method, Some("k_proj".to_string())),
            v_proj: TernaryLinear::from_fp32(v_weights, method, Some("v_proj".to_string())),
            o_proj: TernaryLinear::from_fp32(o_weights, method, Some("o_proj".to_string())),
            config,
            sliding_window: None,
            qk_norm: None,
            name: None,
        }
    }

    /// Create a new ternary attention layer with GQA support
    ///
    /// This constructor accepts K and V weights with reduced dimensions
    /// for Grouped Query Attention (GQA).
    ///
    /// # Arguments
    /// * `q_weights` - Query projection weights [d_model, d_model]
    /// * `k_weights` - Key projection weights [d_model, n_kv_heads * d_head]
    /// * `v_weights` - Value projection weights [d_model, n_kv_heads * d_head]
    /// * `o_weights` - Output projection weights [d_model, d_model]
    /// * `config` - Attention configuration (must have n_kv_heads set)
    pub fn new_gqa(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        o_weights: Array2<f32>,
        config: TernaryAttentionConfig,
    ) -> Self {
        let d_model = config.d_model;
        let n_kv_heads = config.n_kv_heads;
        let d_head = config.d_head;
        let kv_dim = n_kv_heads * d_head;
        let method = config.ternary_method;

        // Validate weight shapes
        assert_eq!(
            q_weights.shape(),
            &[d_model, d_model],
            "Q weights shape mismatch: expected [{}, {}], got {:?}",
            d_model, d_model, q_weights.shape()
        );
        assert_eq!(
            k_weights.shape(),
            &[d_model, kv_dim],
            "K weights shape mismatch: expected [{}, {}], got {:?}",
            d_model, kv_dim, k_weights.shape()
        );
        assert_eq!(
            v_weights.shape(),
            &[d_model, kv_dim],
            "V weights shape mismatch: expected [{}, {}], got {:?}",
            d_model, kv_dim, v_weights.shape()
        );
        assert_eq!(
            o_weights.shape(),
            &[d_model, d_model],
            "O weights shape mismatch: expected [{}, {}], got {:?}",
            d_model, d_model, o_weights.shape()
        );

        Self {
            softmax_scale: 1.0 / (config.d_head as f32).sqrt(),
            q_proj: TernaryLinear::from_fp32(q_weights, method, Some("q_proj".to_string())),
            k_proj: TernaryLinear::from_fp32(k_weights, method, Some("k_proj".to_string())),
            v_proj: TernaryLinear::from_fp32(v_weights, method, Some("v_proj".to_string())),
            o_proj: TernaryLinear::from_fp32(o_weights, method, Some("o_proj".to_string())),
            config,
            sliding_window: None,
            qk_norm: None,
            name: None,
        }
    }

    /// Create a ternary attention layer from pre-created TernaryLinear layers
    ///
    /// This constructor allows building attention with pre-calibrated TernaryLinear
    /// layers that have per-channel scales applied.
    ///
    /// # Arguments
    /// * `q_proj` - Query projection TernaryLinear
    /// * `k_proj` - Key projection TernaryLinear
    /// * `v_proj` - Value projection TernaryLinear
    /// * `o_proj` - Output projection TernaryLinear
    /// * `config` - Attention configuration
    pub fn from_linears(
        q_proj: TernaryLinear,
        k_proj: TernaryLinear,
        v_proj: TernaryLinear,
        o_proj: TernaryLinear,
        config: TernaryAttentionConfig,
    ) -> Self {
        Self {
            softmax_scale: 1.0 / (config.d_head as f32).sqrt(),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            config,
            sliding_window: None,
            qk_norm: None,
            name: None,
        }
    }

    /// Set layer name for debugging
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set sliding window size for local attention
    ///
    /// When set, attention is restricted to a sliding window of the specified size.
    /// Each position can only attend to the current position and the previous
    /// `window - 1` positions.
    ///
    /// # Arguments
    /// * `window` - Size of the sliding attention window
    ///
    /// # Returns
    /// Self with sliding window configured
    pub fn with_sliding_window(mut self, window: usize) -> Self {
        self.sliding_window = Some(window);
        self
    }

    /// Get the sliding window size
    ///
    /// # Returns
    /// The sliding window size if configured, None for global attention
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// Set QKNorm for per-head Q/K normalization
    ///
    /// # Arguments
    /// * `qk_norm` - QKNorm layer for normalizing query and key heads
    ///
    /// # Returns
    /// Self with QKNorm configured
    pub fn with_qk_norm(mut self, qk_norm: QKNorm) -> Self {
        self.qk_norm = Some(qk_norm);
        self
    }

    /// Get the QKNorm layer
    ///
    /// # Returns
    /// Reference to the QKNorm layer if configured, None otherwise
    pub fn qk_norm(&self) -> Option<&QKNorm> {
        self.qk_norm.as_ref()
    }

    /// Get the attention configuration
    pub fn config(&self) -> &TernaryAttentionConfig {
        &self.config
    }

    /// Get layer name
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Compute total memory usage for ternary weights
    pub fn memory_bytes(&self) -> usize {
        self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
    }

    /// Compute average sparsity across all projections
    pub fn average_sparsity(&self) -> f32 {
        (self.q_proj.sparsity()
            + self.k_proj.sparsity()
            + self.v_proj.sparsity()
            + self.o_proj.sparsity())
            / 4.0
    }

    /// Forward pass for ternary attention
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch * seq_len, d_model]
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Output tensor [batch * seq_len, d_model]
    ///
    /// # Algorithm
    /// 1. Project to Q, K, V using TernaryLinear
    /// 2. Reshape to [batch, n_heads, seq_len, d_head]
    /// 3. Compute scores: QK^T / sqrt(d_head)
    /// 4. Apply softmax
    /// 5. Compute attention output: softmax(scores) @ V
    /// 6. Project output using TernaryLinear
    pub fn forward(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let d_model = self.config.d_model;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let d_head = self.config.d_head;

        assert_eq!(
            hidden_states.shape(),
            &[batch_size * seq_len, d_model],
            "Hidden states shape mismatch"
        );

        // Project to Q, K, V
        let q_proj = self.q_proj.forward(hidden_states);
        let k_proj = self.k_proj.forward(hidden_states);
        let v_proj = self.v_proj.forward(hidden_states);

        // Reshape Q to attention format: [batch, n_heads, seq_len, d_head]
        let mut q = reshape_for_attention(&q_proj, batch_size, seq_len, n_heads, d_head);

        // Reshape K, V with GQA support: [batch, n_kv_heads, seq_len, d_head]
        let mut k_raw = reshape_for_attention_gqa(&k_proj, batch_size, seq_len, n_kv_heads, d_head);
        let v_raw = reshape_for_attention_gqa(&v_proj, batch_size, seq_len, n_kv_heads, d_head);

        // Apply QKNorm if configured
        if let Some(ref qk_norm) = self.qk_norm {
            // Apply QKNorm per head
            for b in 0..batch_size {
                for h in 0..n_heads {
                    for t in 0..seq_len {
                        let q_head = q.slice(s![b, h, t, ..]).to_owned();
                        let normalized_q = qk_norm.norm_q(&q_head);
                        q.slice_mut(s![b, h, t, ..]).assign(&normalized_q);
                    }
                }
            }

            for b in 0..batch_size {
                for h in 0..n_kv_heads {
                    for t in 0..seq_len {
                        let k_head = k_raw.slice(s![b, h, t, ..]).to_owned();
                        let normalized_k = qk_norm.norm_k(&k_head);
                        k_raw.slice_mut(s![b, h, t, ..]).assign(&normalized_k);
                    }
                }
            }
        }

        // Broadcast KV heads to match query heads if GQA
        let (k, v) = if n_kv_heads < n_heads {
            (
                broadcast_kv(&k_raw, n_heads, n_kv_heads),
                broadcast_kv(&v_raw, n_heads, n_kv_heads),
            )
        } else {
            (k_raw, v_raw)
        };

        // Compute attention scores with optional sliding window
        let mut scores = Array4::<f32>::zeros((batch_size, n_heads, seq_len, seq_len));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        // Apply sliding window mask if configured
                        let is_within_window = if let Some(window) = self.sliding_window {
                            i >= j && (i - j) < window
                        } else {
                            true // No sliding window, all positions allowed
                        };

                        if is_within_window {
                            let mut dot = 0.0f32;
                            for d in 0..d_head {
                                dot += q[[b, h, i, d]] * k[[b, h, j, d]];
                            }
                            scores[[b, h, i, j]] = dot * self.softmax_scale;
                        } else {
                            // Outside window: set to -inf
                            scores[[b, h, i, j]] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        // Softmax over the last dimension (keys)
        let attention_probs = softmax_4d(&scores);

        // Compute attention output: attention_probs @ V
        let mut attn_output = Array4::<f32>::zeros((batch_size, n_heads, seq_len, d_head));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for d in 0..d_head {
                        let mut sum = 0.0f32;
                        for j in 0..seq_len {
                            sum += attention_probs[[b, h, i, j]] * v[[b, h, j, d]];
                        }
                        attn_output[[b, h, i, d]] = sum;
                    }
                }
            }
        }

        // Reshape back to [batch*seq, d_model]
        let attn_output_2d = reshape_from_attention(&attn_output, batch_size, seq_len, n_heads, d_head);

        // Project output
        self.o_proj.forward(&attn_output_2d)
    }

    /// Forward pass with causal masking
    ///
    /// Same as forward() but applies causal attention mask to prevent
    /// attending to future tokens.
    pub fn forward_causal(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let d_model = self.config.d_model;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let d_head = self.config.d_head;

        assert_eq!(
            hidden_states.shape(),
            &[batch_size * seq_len, d_model],
            "Hidden states shape mismatch"
        );

        // Project to Q, K, V
        let q_proj = self.q_proj.forward(hidden_states);
        let k_proj = self.k_proj.forward(hidden_states);
        let v_proj = self.v_proj.forward(hidden_states);

        // Reshape Q to attention format: [batch, n_heads, seq_len, d_head]
        let mut q = reshape_for_attention(&q_proj, batch_size, seq_len, n_heads, d_head);

        // Reshape K, V with GQA support: [batch, n_kv_heads, seq_len, d_head]
        let mut k_raw = reshape_for_attention_gqa(&k_proj, batch_size, seq_len, n_kv_heads, d_head);
        let v_raw = reshape_for_attention_gqa(&v_proj, batch_size, seq_len, n_kv_heads, d_head);

        // Apply QKNorm if configured
        if let Some(ref qk_norm) = self.qk_norm {
            // Apply QKNorm per head
            for b in 0..batch_size {
                for h in 0..n_heads {
                    for t in 0..seq_len {
                        let q_head = q.slice(s![b, h, t, ..]).to_owned();
                        let normalized_q = qk_norm.norm_q(&q_head);
                        q.slice_mut(s![b, h, t, ..]).assign(&normalized_q);
                    }
                }
            }

            for b in 0..batch_size {
                for h in 0..n_kv_heads {
                    for t in 0..seq_len {
                        let k_head = k_raw.slice(s![b, h, t, ..]).to_owned();
                        let normalized_k = qk_norm.norm_k(&k_head);
                        k_raw.slice_mut(s![b, h, t, ..]).assign(&normalized_k);
                    }
                }
            }
        }

        // Broadcast KV heads to match query heads if GQA
        let (k, v) = if n_kv_heads < n_heads {
            (
                broadcast_kv(&k_raw, n_heads, n_kv_heads),
                broadcast_kv(&v_raw, n_heads, n_kv_heads),
            )
        } else {
            (k_raw, v_raw)
        };

        // Compute attention scores with causal and optional sliding window masking
        let mut scores = Array4::<f32>::zeros((batch_size, n_heads, seq_len, seq_len));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        // Causal mask: only attend to past and current positions
                        let is_causal = j <= i;

                        // Sliding window mask: only attend within window if configured
                        let is_within_window = if let Some(window) = self.sliding_window {
                            i >= j && (i - j) < window
                        } else {
                            true // No sliding window, all positions allowed
                        };

                        if is_causal && is_within_window {
                            let mut dot = 0.0f32;
                            for d in 0..d_head {
                                dot += q[[b, h, i, d]] * k[[b, h, j, d]];
                            }
                            scores[[b, h, i, j]] = dot * self.softmax_scale;
                        } else {
                            // Outside causal or sliding window: set to -inf
                            scores[[b, h, i, j]] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        // Softmax (handles -inf correctly)
        let attention_probs = softmax_4d(&scores);

        // Compute attention output
        let mut attn_output = Array4::<f32>::zeros((batch_size, n_heads, seq_len, d_head));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for d in 0..d_head {
                        let mut sum = 0.0f32;
                        for j in 0..=i {
                            sum += attention_probs[[b, h, i, j]] * v[[b, h, j, d]];
                        }
                        attn_output[[b, h, i, d]] = sum;
                    }
                }
            }
        }

        // Reshape and project output
        let attn_output_2d = reshape_from_attention(&attn_output, batch_size, seq_len, n_heads, d_head);
        self.o_proj.forward(&attn_output_2d)
    }

    /// Full-precision forward pass for reference/testing
    pub fn forward_fp32(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let d_head = self.config.d_head;

        // Use FP32 forward for all projections
        let q_proj = self.q_proj.forward_fp32(hidden_states);
        let k_proj = self.k_proj.forward_fp32(hidden_states);
        let v_proj = self.v_proj.forward_fp32(hidden_states);

        // Reshape Q to attention format: [batch, n_heads, seq_len, d_head]
        let q = reshape_for_attention(&q_proj, batch_size, seq_len, n_heads, d_head);

        // Reshape K, V with GQA support
        let k_raw = reshape_for_attention_gqa(&k_proj, batch_size, seq_len, n_kv_heads, d_head);
        let v_raw = reshape_for_attention_gqa(&v_proj, batch_size, seq_len, n_kv_heads, d_head);

        // Broadcast KV heads to match query heads if GQA
        let (k, v) = if n_kv_heads < n_heads {
            (
                broadcast_kv(&k_raw, n_heads, n_kv_heads),
                broadcast_kv(&v_raw, n_heads, n_kv_heads),
            )
        } else {
            (k_raw, v_raw)
        };

        // Compute scores in FP32
        let mut scores = Array4::<f32>::zeros((batch_size, n_heads, seq_len, seq_len));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let mut dot = 0.0f32;
                        for d in 0..d_head {
                            dot += q[[b, h, i, d]] * k[[b, h, j, d]];
                        }
                        scores[[b, h, i, j]] = dot * self.softmax_scale;
                    }
                }
            }
        }

        let attention_probs = softmax_4d(&scores);

        let mut attn_output = Array4::<f32>::zeros((batch_size, n_heads, seq_len, d_head));
        for b in 0..batch_size {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    for d in 0..d_head {
                        let mut sum = 0.0f32;
                        for j in 0..seq_len {
                            sum += attention_probs[[b, h, i, j]] * v[[b, h, j, d]];
                        }
                        attn_output[[b, h, i, d]] = sum;
                    }
                }
            }
        }

        let attn_output_2d = reshape_from_attention(&attn_output, batch_size, seq_len, n_heads, d_head);
        self.o_proj.forward_fp32(&attn_output_2d)
    }

    /// Compute MSE between quantized and FP32 forward pass
    pub fn compute_error(&self, hidden_states: &Array2<f32>, batch_size: usize, seq_len: usize) -> f32 {
        let quantized = self.forward(hidden_states, batch_size, seq_len);
        let fp32 = self.forward_fp32(hidden_states, batch_size, seq_len);

        let diff = &quantized - &fp32;
        diff.iter().map(|&x| x * x).sum::<f32>() / diff.len() as f32
    }
}

/// Softmax over the last dimension of a 4D tensor
fn softmax_4d(scores: &Array4<f32>) -> Array4<f32> {
    let (batch, n_heads, seq_q, seq_k) = scores.dim();
    let mut probs = Array4::<f32>::zeros((batch, n_heads, seq_q, seq_k));

    for b in 0..batch {
        for h in 0..n_heads {
            for i in 0..seq_q {
                // Find max for numerical stability
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..seq_k {
                    max_val = max_val.max(scores[[b, h, i, j]]);
                }

                // Compute exp(x - max) and sum
                let mut sum = 0.0f32;
                for j in 0..seq_k {
                    let exp_val = (scores[[b, h, i, j]] - max_val).exp();
                    probs[[b, h, i, j]] = exp_val;
                    sum += exp_val;
                }

                // Normalize
                if sum > 0.0 {
                    for j in 0..seq_k {
                        probs[[b, h, i, j]] /= sum;
                    }
                }
            }
        }
    }

    probs
}

/// Reshape attention output back to 2D
///
/// [batch, n_heads, seq_len, d_head] -> [batch * seq_len, d_model]
fn reshape_from_attention(
    tensor: &Array4<f32>,
    batch_size: usize,
    seq_len: usize,
    n_heads: usize,
    d_head: usize,
) -> Array2<f32> {
    let d_model = n_heads * d_head;
    let mut result = Array2::<f32>::zeros((batch_size * seq_len, d_model));

    for b in 0..batch_size {
        for t in 0..seq_len {
            let row_idx = b * seq_len + t;
            for h in 0..n_heads {
                for d in 0..d_head {
                    result[[row_idx, h * d_head + d]] = tensor[[b, h, t, d]];
                }
            }
        }
    }

    result
}

/// Broadcast KV heads to match query heads for GQA
///
/// Each KV head is shared by (n_heads / n_kv_heads) query heads.
///
/// # Arguments
/// * `kv` - KV tensor [batch, n_kv_heads, seq_len, d_head]
/// * `n_heads` - Number of query heads
/// * `n_kv_heads` - Number of KV heads
///
/// # Returns
/// Broadcast KV tensor [batch, n_heads, seq_len, d_head]
pub fn broadcast_kv(kv: &Array4<f32>, n_heads: usize, n_kv_heads: usize) -> Array4<f32> {
    let (batch, _, seq_len, d_head) = kv.dim();
    let n_kv_groups = n_heads / n_kv_heads;

    let mut result = Array4::<f32>::zeros((batch, n_heads, seq_len, d_head));

    for b in 0..batch {
        for kv_head in 0..n_kv_heads {
            // This KV head serves query heads [kv_head * n_kv_groups .. (kv_head + 1) * n_kv_groups]
            for group_idx in 0..n_kv_groups {
                let q_head = kv_head * n_kv_groups + group_idx;
                for s in 0..seq_len {
                    for d in 0..d_head {
                        result[[b, q_head, s, d]] = kv[[b, kv_head, s, d]];
                    }
                }
            }
        }
    }

    result
}

/// Reshape for attention with GQA support
///
/// [batch * seq_len, kv_dim] -> [batch, n_kv_heads, seq_len, d_head]
fn reshape_for_attention_gqa(
    tensor: &Array2<f32>,
    batch_size: usize,
    seq_len: usize,
    n_kv_heads: usize,
    d_head: usize,
) -> Array4<f32> {
    let mut result = Array4::<f32>::zeros((batch_size, n_kv_heads, seq_len, d_head));

    for b in 0..batch_size {
        for t in 0..seq_len {
            let row_idx = b * seq_len + t;
            for h in 0..n_kv_heads {
                for d in 0..d_head {
                    result[[b, h, t, d]] = tensor[[row_idx, h * d_head + d]];
                }
            }
        }
    }

    result
}

#[cfg(test)]
mod ternary_attention_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_ternary_attention_config() {
        let config = TernaryAttentionConfig::new(64, 4);
        assert_eq!(config.d_model, 64);
        assert_eq!(config.n_heads, 4);
        assert_eq!(config.d_head, 16);
    }

    #[test]
    fn test_ternary_attention_creation() {
        let d_model = 64;
        let n_heads = 4;

        let q_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i + j) as f32 - 64.0) * 0.01
        });
        let k_weights = q_weights.clone();
        let v_weights = q_weights.clone();
        let o_weights = q_weights.clone();

        let config = TernaryAttentionConfig::new(d_model, n_heads);
        let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);

        assert!(attn.memory_bytes() > 0);
        assert!(attn.average_sparsity() >= 0.0);
    }

    #[test]
    fn test_ternary_attention_forward_shape() {
        let d_model = 64;
        let n_heads = 4;
        let batch_size = 2;
        let seq_len = 8;

        let q_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
        });
        let k_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
        });
        let v_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
        });
        let o_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
        });

        let config = TernaryAttentionConfig::new(d_model, n_heads);
        let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);

        let hidden = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = attn.forward(&hidden, batch_size, seq_len);
        assert_eq!(output.shape(), &[batch_size * seq_len, d_model]);
    }

    #[test]
    fn test_ternary_attention_produces_finite() {
        let d_model = 64;
        let n_heads = 4;
        let batch_size = 1;
        let seq_len = 4;

        let q_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i + j) as f32 - 64.0) * 0.01
        });
        let k_weights = q_weights.clone();
        let v_weights = q_weights.clone();
        let o_weights = q_weights.clone();

        let config = TernaryAttentionConfig::new(d_model, n_heads);
        let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);

        let hidden = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i * d_model + j) as f32 * 0.01
        });

        let output = attn.forward(&hidden, batch_size, seq_len);

        for &v in output.iter() {
            assert!(v.is_finite(), "Output contains non-finite value: {}", v);
        }
    }

    #[test]
    fn test_ternary_attention_causal() {
        let d_model = 64;
        let n_heads = 4;
        let batch_size = 1;
        let seq_len = 4;

        let q_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i + j) as f32 - 64.0) * 0.01
        });
        let k_weights = q_weights.clone();
        let v_weights = q_weights.clone();
        let o_weights = q_weights.clone();

        let config = TernaryAttentionConfig::new(d_model, n_heads);
        let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);

        let hidden = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i * d_model + j) as f32 * 0.01
        });

        let output = attn.forward_causal(&hidden, batch_size, seq_len);
        assert_eq!(output.shape(), &[batch_size * seq_len, d_model]);

        for &v in output.iter() {
            assert!(v.is_finite(), "Causal output contains non-finite value");
        }
    }

    #[test]
    fn test_ternary_attention_error_bounded() {
        let d_model = 64;
        let n_heads = 4;
        let batch_size = 1;
        let seq_len = 4;

        let q_weights = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i + j) as f32 - 64.0) * 0.01
        });
        let k_weights = q_weights.clone();
        let v_weights = q_weights.clone();
        let o_weights = q_weights.clone();

        let config = TernaryAttentionConfig::new(d_model, n_heads);
        let attn = TernaryAttention::new(q_weights, k_weights, v_weights, o_weights, config);

        let hidden = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i * d_model + j) as f32 * 0.01
        });

        let error = attn.compute_error(&hidden, batch_size, seq_len);
        assert!(error.is_finite());
        assert!(error >= 0.0);
    }
}
