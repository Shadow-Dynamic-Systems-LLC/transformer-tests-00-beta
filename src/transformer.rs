//! Transformer blocks and models with ternary quantization
//!
//! Implements end-to-end transformer inference using ternary weights and INT8 activations,
//! following the SDS specification for mixed-precision inference.
//!
//! # Architecture (SDS-ARCH)
//!
//! ## Precision Boundaries (per SDS-ADD §5.2)
//! - **Ternary**: Weight matrices (2 bits via bitplane encoding)
//! - **INT8**: Activations (dynamic quantization per batch)
//! - **INT32**: Accumulation (safe for d ≤ 16M)
//! - **FP32**: Boundaries (norms, softmax, embeddings)
//!
//! ## Block Structure
//! ```text
//! x → LayerNorm → Attention → + → LayerNorm → FFN → + → output
//!  ↘________________↗      ↘________________↗
//!       residual               residual
//! ```
//!
//! # Memory Efficiency
//! Ternary weights provide:
//! - 4x compression vs INT8
//! - 16x compression vs FP32

use ndarray::{Array1, Array2};
use crate::attention::{TernaryAttention, TernaryAttentionConfig};
use crate::layers::{TernaryFFN, TernaryLinear, TernaryMethod, FFNActivation, FFNType};
use crate::norms::{RMSNorm, LayerNorm};

// ============================================================================
// Normalization Type
// ============================================================================

/// Normalization type for transformer blocks
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormType {
    /// RMSNorm (Llama, Mistral)
    #[default]
    RMSNorm,
    /// LayerNorm (GPT-2, BERT)
    LayerNorm,
}

/// Wrapper for normalization layers
#[derive(Debug, Clone)]
pub enum Norm {
    RMSNorm(RMSNorm),
    LayerNorm(LayerNorm),
}

impl Norm {
    /// Create a new RMSNorm
    pub fn rms(weight: Array1<f32>, eps: f32) -> Self {
        Norm::RMSNorm(RMSNorm::new(weight, eps))
    }

    /// Create a new LayerNorm
    pub fn layer(weight: Array1<f32>, bias: Array1<f32>, eps: f32) -> Self {
        Norm::LayerNorm(LayerNorm::new(weight, bias, eps))
    }

    /// Create RMSNorm with ones initialization
    pub fn rms_ones(d_model: usize, eps: f32) -> Self {
        Norm::RMSNorm(RMSNorm::ones(d_model, eps))
    }

    /// Create LayerNorm with default initialization
    pub fn layer_default(d_model: usize, eps: f32) -> Self {
        Norm::LayerNorm(LayerNorm::default_init(d_model, eps))
    }

    /// Forward pass
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        match self {
            Norm::RMSNorm(n) => n.forward(x),
            Norm::LayerNorm(n) => n.forward(x),
        }
    }

    /// Get hidden dimension
    pub fn d_model(&self) -> usize {
        match self {
            Norm::RMSNorm(n) => n.d_model(),
            Norm::LayerNorm(n) => n.d_model(),
        }
    }
}

// ============================================================================
// Transformer Block Configuration
// ============================================================================

/// Configuration for a ternary transformer block
#[derive(Debug, Clone)]
pub struct TernaryBlockConfig {
    /// Model dimension
    pub d_model: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Number of KV heads for GQA (None = MHA, same as n_heads)
    pub n_kv_heads: Option<usize>,
    /// Intermediate size for FFN
    pub intermediate_size: usize,
    /// Normalization type
    pub norm_type: NormType,
    /// FFN type (Standard or Gated)
    pub ffn_type: FFNType,
    /// FFN activation (GELU or SiLU)
    pub activation: FFNActivation,
    /// Ternary quantization method
    pub ternary_method: TernaryMethod,
    /// Layer norm epsilon
    pub norm_eps: f32,
    /// RoPE configuration (None for learned positions)
    pub rope_config: Option<crate::rope::RoPEConfig>,
    /// Whether this block uses RoPE (for selective RoPE pattern)
    pub use_rope: bool,
}

impl TernaryBlockConfig {
    /// Create a new block configuration
    pub fn new(d_model: usize, n_heads: usize, intermediate_size: usize) -> Self {
        Self {
            d_model,
            n_heads,
            n_kv_heads: None,
            intermediate_size,
            norm_type: NormType::RMSNorm,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-6,
            rope_config: None,
            use_rope: false,
        }
    }

    /// Create GPT-2 Small configuration
    pub fn gpt2_small() -> Self {
        Self {
            d_model: 768,
            n_heads: 12,
            n_kv_heads: None,
            intermediate_size: 3072,
            norm_type: NormType::LayerNorm,
            ffn_type: FFNType::Standard,
            activation: FFNActivation::GELU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-5,
            rope_config: None,
            use_rope: false,
        }
    }

    /// Create GPT-2 Medium configuration
    pub fn gpt2_medium() -> Self {
        Self {
            d_model: 1024,
            n_heads: 16,
            n_kv_heads: None,
            intermediate_size: 4096,
            norm_type: NormType::LayerNorm,
            ffn_type: FFNType::Standard,
            activation: FFNActivation::GELU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-5,
            rope_config: None,
            use_rope: false,
        }
    }

    /// Create Llama-style configuration
    pub fn llama_style(d_model: usize, n_heads: usize, intermediate_size: usize) -> Self {
        Self {
            d_model,
            n_heads,
            n_kv_heads: None,
            intermediate_size,
            norm_type: NormType::RMSNorm,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-6,
            rope_config: None,
            use_rope: false,
        }
    }

    /// Set normalization type
    pub fn with_norm_type(mut self, norm_type: NormType) -> Self {
        self.norm_type = norm_type;
        self
    }

    /// Set FFN type
    pub fn with_ffn_type(mut self, ffn_type: FFNType) -> Self {
        self.ffn_type = ffn_type;
        self
    }

    /// Set activation function
    pub fn with_activation(mut self, activation: FFNActivation) -> Self {
        self.activation = activation;
        self
    }

    /// Set ternary method
    pub fn with_ternary_method(mut self, method: TernaryMethod) -> Self {
        self.ternary_method = method;
        self
    }

    /// Set number of KV heads for GQA
    pub fn with_kv_heads(mut self, n_kv_heads: usize) -> Self {
        self.n_kv_heads = Some(n_kv_heads);
        self
    }

    /// Set RoPE configuration
    pub fn with_rope(mut self, rope_config: crate::rope::RoPEConfig) -> Self {
        self.rope_config = Some(rope_config);
        self.use_rope = true;
        self
    }

    /// Set whether this block uses RoPE
    pub fn with_use_rope(mut self, use_rope: bool) -> Self {
        self.use_rope = use_rope;
        self
    }
}

// ============================================================================
// Transformer Block
// ============================================================================

/// Ternary transformer block
///
/// A single transformer layer consisting of:
/// - Pre-norm → Attention → Residual
/// - Pre-norm → FFN → Residual
///
/// # Example
/// ```no_run
/// use sds_quantization::transformer::{TernaryBlock, TernaryBlockConfig};
/// use ndarray::Array2;
///
/// let config = TernaryBlockConfig::gpt2_small();
/// // Create weights (normally loaded from checkpoint)
/// let q = Array2::zeros((768, 768));
/// let k = Array2::zeros((768, 768));
/// let v = Array2::zeros((768, 768));
/// let o = Array2::zeros((768, 768));
/// let up = Array2::zeros((768, 3072));
/// let down = Array2::zeros((3072, 768));
///
/// let block = TernaryBlock::standard(
///     q, k, v, o,
///     up, down,
///     None, None, None, None,  // Use default norms
///     config,
/// );
///
/// let x = Array2::zeros((16, 768));
/// let output = block.forward(&x, 2, 8); // batch=2, seq=8
/// ```
#[derive(Debug, Clone)]
pub struct TernaryBlock {
    /// Configuration
    config: TernaryBlockConfig,
    /// Pre-attention normalization
    attn_norm: Norm,
    /// Attention layer
    attention: TernaryAttention,
    /// Pre-FFN normalization
    ffn_norm: Norm,
    /// Feed-forward network
    ffn: TernaryFFN,
    /// Layer index (for debugging)
    layer_idx: Option<usize>,
}

impl TernaryBlock {
    /// Create a standard (GPT-2 style) transformer block
    ///
    /// # Arguments
    /// * `q_weights` - Query projection [d_model, d_model]
    /// * `k_weights` - Key projection [d_model, d_model]
    /// * `v_weights` - Value projection [d_model, d_model]
    /// * `o_weights` - Output projection [d_model, d_model]
    /// * `up_weights` - FFN up projection [d_model, intermediate_size]
    /// * `down_weights` - FFN down projection [intermediate_size, d_model]
    /// * `attn_norm_weight` - Attention norm weight (optional)
    /// * `attn_norm_bias` - Attention norm bias (for LayerNorm, optional)
    /// * `ffn_norm_weight` - FFN norm weight (optional)
    /// * `ffn_norm_bias` - FFN norm bias (for LayerNorm, optional)
    /// * `config` - Block configuration
    pub fn standard(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        o_weights: Array2<f32>,
        up_weights: Array2<f32>,
        down_weights: Array2<f32>,
        attn_norm_weight: Option<Array1<f32>>,
        attn_norm_bias: Option<Array1<f32>>,
        ffn_norm_weight: Option<Array1<f32>>,
        ffn_norm_bias: Option<Array1<f32>>,
        config: TernaryBlockConfig,
    ) -> Self {
        let d_model = config.d_model;
        let method = config.ternary_method;

        // Create attention
        let attn_config = TernaryAttentionConfig::new(d_model, config.n_heads)
            .with_method(method);
        let attention = TernaryAttention::new(
            q_weights, k_weights, v_weights, o_weights, attn_config,
        );

        // Create FFN
        let ffn = TernaryFFN::standard(
            up_weights, down_weights, config.activation, method,
        );

        // Create norms
        let attn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            attn_norm_weight,
            attn_norm_bias,
        );
        let ffn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            ffn_norm_weight,
            ffn_norm_bias,
        );

        Self {
            config,
            attn_norm,
            attention,
            ffn_norm,
            ffn,
            layer_idx: None,
        }
    }

    /// Create a gated (Llama style) transformer block
    ///
    /// # Arguments
    /// * `q_weights` - Query projection [d_model, d_model]
    /// * `k_weights` - Key projection [d_model, d_model]
    /// * `v_weights` - Value projection [d_model, d_model]
    /// * `o_weights` - Output projection [d_model, d_model]
    /// * `gate_weights` - FFN gate projection [d_model, intermediate_size]
    /// * `up_weights` - FFN up projection [d_model, intermediate_size]
    /// * `down_weights` - FFN down projection [intermediate_size, d_model]
    /// * `attn_norm_weight` - Attention norm weight (optional)
    /// * `ffn_norm_weight` - FFN norm weight (optional)
    /// * `config` - Block configuration
    pub fn gated(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        o_weights: Array2<f32>,
        gate_weights: Array2<f32>,
        up_weights: Array2<f32>,
        down_weights: Array2<f32>,
        attn_norm_weight: Option<Array1<f32>>,
        ffn_norm_weight: Option<Array1<f32>>,
        config: TernaryBlockConfig,
    ) -> Self {
        let d_model = config.d_model;
        let method = config.ternary_method;

        // Create attention
        let attn_config = TernaryAttentionConfig::new(d_model, config.n_heads)
            .with_method(method);
        let attention = TernaryAttention::new(
            q_weights, k_weights, v_weights, o_weights, attn_config,
        );

        // Create gated FFN
        let ffn = TernaryFFN::gated(gate_weights, up_weights, down_weights, method);

        // Create norms (RMSNorm for Llama-style, no bias)
        let attn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            attn_norm_weight,
            None,
        );
        let ffn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            ffn_norm_weight,
            None,
        );

        Self {
            config,
            attn_norm,
            attention,
            ffn_norm,
            ffn,
            layer_idx: None,
        }
    }

    /// Create a gated GQA (Grouped Query Attention) transformer block
    ///
    /// This is for SmolLM3 and similar models that use:
    /// - Gated FFN (SwiGLU)
    /// - Grouped Query Attention (fewer KV heads than Q heads)
    /// - Optional RoPE
    ///
    /// # Arguments
    /// * `q_weights` - Query projection [d_model, d_model]
    /// * `k_weights` - Key projection [d_model, d_kv] (reduced for GQA)
    /// * `v_weights` - Value projection [d_model, d_kv] (reduced for GQA)
    /// * `o_weights` - Output projection [d_model, d_model]
    /// * `gate_weights` - FFN gate projection [d_model, intermediate_size]
    /// * `up_weights` - FFN up projection [d_model, intermediate_size]
    /// * `down_weights` - FFN down projection [intermediate_size, d_model]
    /// * `attn_norm_weight` - Attention norm weight (optional)
    /// * `ffn_norm_weight` - FFN norm weight (optional)
    /// * `config` - Block configuration (must have n_kv_heads set)
    pub fn gated_gqa(
        q_weights: Array2<f32>,
        k_weights: Array2<f32>,
        v_weights: Array2<f32>,
        o_weights: Array2<f32>,
        gate_weights: Array2<f32>,
        up_weights: Array2<f32>,
        down_weights: Array2<f32>,
        attn_norm_weight: Option<Array1<f32>>,
        ffn_norm_weight: Option<Array1<f32>>,
        config: TernaryBlockConfig,
    ) -> Self {
        let d_model = config.d_model;
        let method = config.ternary_method;

        // Create GQA attention
        let n_kv_heads = config.n_kv_heads.unwrap_or(config.n_heads);
        let mut attn_config = TernaryAttentionConfig::new(d_model, config.n_heads)
            .with_method(method)
            .with_kv_heads(n_kv_heads);

        // Add RoPE config if present
        if let Some(ref rope_config) = config.rope_config {
            attn_config = attn_config.with_rope(rope_config.clone());
        }

        let attention = TernaryAttention::new_gqa(
            q_weights, k_weights, v_weights, o_weights, attn_config,
        );

        // Create gated FFN
        let ffn = TernaryFFN::gated(gate_weights, up_weights, down_weights, method);

        // Create norms (RMSNorm for Llama-style, no bias)
        let attn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            attn_norm_weight,
            None,
        );
        let ffn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            ffn_norm_weight,
            None,
        );

        Self {
            config,
            attn_norm,
            attention,
            ffn_norm,
            ffn,
            layer_idx: None,
        }
    }

    /// Create a standard transformer block from pre-created TernaryLinear layers
    ///
    /// This constructor allows building blocks with pre-calibrated TernaryLinear
    /// layers that have per-channel scales applied.
    ///
    /// # Arguments
    /// * `q_proj` - Query projection TernaryLinear
    /// * `k_proj` - Key projection TernaryLinear
    /// * `v_proj` - Value projection TernaryLinear
    /// * `o_proj` - Output projection TernaryLinear
    /// * `up_proj` - FFN up projection TernaryLinear
    /// * `down_proj` - FFN down projection TernaryLinear
    /// * `attn_norm_weight` - Attention norm weight (optional)
    /// * `attn_norm_bias` - Attention norm bias (for LayerNorm, optional)
    /// * `ffn_norm_weight` - FFN norm weight (optional)
    /// * `ffn_norm_bias` - FFN norm bias (for LayerNorm, optional)
    /// * `config` - Block configuration
    pub fn from_components_standard(
        q_proj: TernaryLinear,
        k_proj: TernaryLinear,
        v_proj: TernaryLinear,
        o_proj: TernaryLinear,
        up_proj: TernaryLinear,
        down_proj: TernaryLinear,
        attn_norm_weight: Option<Array1<f32>>,
        attn_norm_bias: Option<Array1<f32>>,
        ffn_norm_weight: Option<Array1<f32>>,
        ffn_norm_bias: Option<Array1<f32>>,
        config: TernaryBlockConfig,
    ) -> Self {
        let d_model = config.d_model;

        // Create attention from TernaryLinear components
        let attn_config = TernaryAttentionConfig::new(d_model, config.n_heads)
            .with_method(config.ternary_method);
        let attention = TernaryAttention::from_linears(q_proj, k_proj, v_proj, o_proj, attn_config);

        // Create FFN from TernaryLinear components
        let ffn = TernaryFFN::from_linears_standard(up_proj, down_proj, config.activation);

        // Create norms
        let attn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            attn_norm_weight,
            attn_norm_bias,
        );
        let ffn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            ffn_norm_weight,
            ffn_norm_bias,
        );

        Self {
            config,
            attn_norm,
            attention,
            ffn_norm,
            ffn,
            layer_idx: None,
        }
    }

    /// Create a gated transformer block from pre-created TernaryLinear layers
    ///
    /// This constructor allows building blocks with pre-calibrated TernaryLinear
    /// layers that have per-channel scales applied.
    ///
    /// # Arguments
    /// * `q_proj` - Query projection TernaryLinear
    /// * `k_proj` - Key projection TernaryLinear
    /// * `v_proj` - Value projection TernaryLinear
    /// * `o_proj` - Output projection TernaryLinear
    /// * `gate_proj` - FFN gate projection TernaryLinear
    /// * `up_proj` - FFN up projection TernaryLinear
    /// * `down_proj` - FFN down projection TernaryLinear
    /// * `attn_norm_weight` - Attention norm weight (optional)
    /// * `ffn_norm_weight` - FFN norm weight (optional)
    /// * `config` - Block configuration
    pub fn from_components_gated(
        q_proj: TernaryLinear,
        k_proj: TernaryLinear,
        v_proj: TernaryLinear,
        o_proj: TernaryLinear,
        gate_proj: TernaryLinear,
        up_proj: TernaryLinear,
        down_proj: TernaryLinear,
        attn_norm_weight: Option<Array1<f32>>,
        ffn_norm_weight: Option<Array1<f32>>,
        config: TernaryBlockConfig,
    ) -> Self {
        let d_model = config.d_model;

        // Create attention from TernaryLinear components
        let attn_config = TernaryAttentionConfig::new(d_model, config.n_heads)
            .with_method(config.ternary_method);
        let attention = TernaryAttention::from_linears(q_proj, k_proj, v_proj, o_proj, attn_config);

        // Create gated FFN from TernaryLinear components
        let ffn = TernaryFFN::from_linears_gated(gate_proj, up_proj, down_proj);

        // Create norms (RMSNorm for Llama-style, no bias)
        let attn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            attn_norm_weight,
            None,
        );
        let ffn_norm = Self::create_norm(
            config.norm_type,
            d_model,
            config.norm_eps,
            ffn_norm_weight,
            None,
        );

        Self {
            config,
            attn_norm,
            attention,
            ffn_norm,
            ffn,
            layer_idx: None,
        }
    }

    /// Helper to create a norm layer
    fn create_norm(
        norm_type: NormType,
        d_model: usize,
        eps: f32,
        weight: Option<Array1<f32>>,
        bias: Option<Array1<f32>>,
    ) -> Norm {
        match norm_type {
            NormType::RMSNorm => {
                let w = weight.unwrap_or_else(|| Array1::ones(d_model));
                Norm::rms(w, eps)
            }
            NormType::LayerNorm => {
                let w = weight.unwrap_or_else(|| Array1::ones(d_model));
                let b = bias.unwrap_or_else(|| Array1::zeros(d_model));
                Norm::layer(w, b, eps)
            }
        }
    }

    /// Set layer index for debugging
    pub fn with_layer_idx(mut self, idx: usize) -> Self {
        self.layer_idx = Some(idx);
        self
    }

    /// Get configuration
    pub fn config(&self) -> &TernaryBlockConfig {
        &self.config
    }

    /// Get hidden dimension
    pub fn d_model(&self) -> usize {
        self.config.d_model
    }

    /// Compute total memory usage in bytes
    pub fn memory_bytes(&self) -> usize {
        self.attention.memory_bytes() + self.ffn.memory_bytes()
    }

    /// Compute average sparsity
    pub fn average_sparsity(&self) -> f32 {
        (self.attention.average_sparsity() + self.ffn.average_sparsity()) / 2.0
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [batch * seq_len, d_model]
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Output tensor [batch * seq_len, d_model]
    pub fn forward(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        // Pre-norm attention
        let normed = self.attn_norm.forward(hidden_states);
        let attn_out = self.attention.forward(&normed, batch_size, seq_len);

        // Residual connection
        let residual1 = hidden_states + &attn_out;

        // Pre-norm FFN
        let normed2 = self.ffn_norm.forward(&residual1);
        let ffn_out = self.ffn.forward(&normed2);

        // Residual connection
        &residual1 + &ffn_out
    }

    /// Forward pass with causal masking
    pub fn forward_causal(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        // Pre-norm attention (causal)
        let normed = self.attn_norm.forward(hidden_states);
        let attn_out = self.attention.forward_causal(&normed, batch_size, seq_len);

        // Residual connection
        let residual1 = hidden_states + &attn_out;

        // Pre-norm FFN
        let normed2 = self.ffn_norm.forward(&residual1);
        let ffn_out = self.ffn.forward(&normed2);

        // Residual connection
        &residual1 + &ffn_out
    }

    /// FP32 forward pass for reference
    pub fn forward_fp32(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let normed = self.attn_norm.forward(hidden_states);
        let attn_out = self.attention.forward_fp32(&normed, batch_size, seq_len);
        let residual1 = hidden_states + &attn_out;

        let normed2 = self.ffn_norm.forward(&residual1);
        let ffn_out = self.ffn.forward_fp32(&normed2);

        &residual1 + &ffn_out
    }

    /// Compute MSE between quantized and FP32 forward
    pub fn compute_error(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> f32 {
        let quantized = self.forward(hidden_states, batch_size, seq_len);
        let fp32 = self.forward_fp32(hidden_states, batch_size, seq_len);

        let diff = &quantized - &fp32;
        diff.iter().map(|&x| x * x).sum::<f32>() / diff.len() as f32
    }
}

// ============================================================================
// Transformer Model Configuration
// ============================================================================

/// Configuration for a complete transformer model
#[derive(Debug, Clone)]
pub struct TernaryModelConfig {
    /// Vocabulary size
    pub vocab_size: usize,
    /// Model dimension
    pub d_model: usize,
    /// Number of transformer layers
    pub n_layers: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Number of KV heads for GQA (None = MHA, same as n_heads)
    pub n_kv_heads: Option<usize>,
    /// Intermediate size for FFN
    pub intermediate_size: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Normalization type
    pub norm_type: NormType,
    /// FFN type
    pub ffn_type: FFNType,
    /// FFN activation
    pub activation: FFNActivation,
    /// Ternary method
    pub ternary_method: TernaryMethod,
    /// Norm epsilon
    pub norm_eps: f32,
    /// Whether to tie input and output embeddings
    pub tie_embeddings: bool,
    /// RoPE configuration (None for learned positions)
    pub rope_config: Option<crate::rope::RoPEConfig>,
    /// Pattern for selective RoPE: which layers use RoPE
    /// Pattern repeats cyclically (e.g., [true, true, true, false] means every 4th layer skips RoPE)
    pub rope_pattern: Option<Vec<bool>>,
}

impl TernaryModelConfig {
    /// Create a new model configuration
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        intermediate_size: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads: None,
            intermediate_size,
            max_seq_len,
            norm_type: NormType::RMSNorm,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-6,
            tie_embeddings: false,
            rope_config: None,
            rope_pattern: None,
        }
    }

    /// Create GPT-2 Small configuration
    pub fn gpt2_small() -> Self {
        Self {
            vocab_size: 50257,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: None,
            intermediate_size: 3072,
            max_seq_len: 1024,
            norm_type: NormType::LayerNorm,
            ffn_type: FFNType::Standard,
            activation: FFNActivation::GELU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-5,
            tie_embeddings: true,
            rope_config: None,
            rope_pattern: None,
        }
    }

    /// Create TinyLlama configuration
    pub fn tiny_llama() -> Self {
        Self {
            vocab_size: 32000,
            d_model: 2048,
            n_layers: 22,
            n_heads: 32,
            n_kv_heads: Some(4),
            intermediate_size: 5632,
            max_seq_len: 2048,
            norm_type: NormType::RMSNorm,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-6,
            tie_embeddings: false,
            rope_config: Some(crate::rope::RoPEConfig::llama(64, 2048)),
            rope_pattern: None, // All layers use RoPE
        }
    }

    /// Create SmolLM3-3B configuration
    ///
    /// SmolLM3 features:
    /// - 2048 model dimension, 16 heads, 4 KV heads (GQA 4:1 ratio)
    /// - 36 layers with [1,1,1,0] RoPE pattern (every 4th layer skips RoPE)
    /// - RoPE with theta = 5,000,000 for 64K context
    /// - Tied embeddings
    pub fn smollm3_3b() -> Self {
        Self {
            vocab_size: 128256,
            d_model: 2048,
            n_layers: 36,
            n_heads: 16,
            n_kv_heads: Some(4),
            intermediate_size: 11008,
            max_seq_len: 65536,
            norm_type: NormType::RMSNorm,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            norm_eps: 1e-6,
            tie_embeddings: true,
            rope_config: Some(crate::rope::RoPEConfig::smollm3()),
            rope_pattern: Some(vec![true, true, true, false]), // [1,1,1,0] pattern
        }
    }

    /// Get block configuration for this model (without layer-specific settings)
    pub fn block_config(&self) -> TernaryBlockConfig {
        TernaryBlockConfig {
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            intermediate_size: self.intermediate_size,
            norm_type: self.norm_type,
            ffn_type: self.ffn_type,
            activation: self.activation,
            ternary_method: self.ternary_method,
            norm_eps: self.norm_eps,
            rope_config: self.rope_config.clone(),
            use_rope: self.rope_config.is_some(),
        }
    }

    /// Get block configuration for a specific layer (respects RoPE pattern)
    pub fn block_config_for_layer(&self, layer: usize) -> TernaryBlockConfig {
        let use_rope = self.uses_rope(layer);
        TernaryBlockConfig {
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            intermediate_size: self.intermediate_size,
            norm_type: self.norm_type,
            ffn_type: self.ffn_type,
            activation: self.activation,
            ternary_method: self.ternary_method,
            norm_eps: self.norm_eps,
            rope_config: if use_rope { self.rope_config.clone() } else { None },
            use_rope,
        }
    }

    /// Check if a layer uses RoPE based on the pattern
    ///
    /// If no RoPE config or pattern is set, returns false.
    /// If RoPE config is set but no pattern, all layers use RoPE.
    /// If both are set, uses the cyclic pattern.
    pub fn uses_rope(&self, layer: usize) -> bool {
        if self.rope_config.is_none() {
            return false;
        }
        match &self.rope_pattern {
            Some(pattern) if !pattern.is_empty() => {
                pattern[layer % pattern.len()]
            }
            _ => true, // No pattern = all layers use RoPE
        }
    }

    /// Set norm type
    pub fn with_norm_type(mut self, norm_type: NormType) -> Self {
        self.norm_type = norm_type;
        self
    }

    /// Set FFN type
    pub fn with_ffn_type(mut self, ffn_type: FFNType) -> Self {
        self.ffn_type = ffn_type;
        self
    }

    /// Set ternary method
    pub fn with_ternary_method(mut self, method: TernaryMethod) -> Self {
        self.ternary_method = method;
        self
    }

    /// Set embedding tying
    pub fn with_tie_embeddings(mut self, tie: bool) -> Self {
        self.tie_embeddings = tie;
        self
    }

    /// Set number of KV heads for GQA
    pub fn with_kv_heads(mut self, n_kv_heads: usize) -> Self {
        self.n_kv_heads = Some(n_kv_heads);
        self
    }

    /// Set RoPE configuration
    pub fn with_rope_config(mut self, rope_config: crate::rope::RoPEConfig) -> Self {
        self.rope_config = Some(rope_config);
        self
    }

    /// Set RoPE pattern for selective RoPE
    ///
    /// # Panics
    /// Panics if pattern is empty
    pub fn with_rope_pattern(mut self, pattern: Vec<bool>) -> Self {
        assert!(!pattern.is_empty(), "RoPE pattern cannot be empty");
        self.rope_pattern = Some(pattern);
        self
    }
}

// ============================================================================
// Transformer Model
// ============================================================================

/// Ternary Transformer Model
///
/// A complete transformer with:
/// - Token embeddings (FP32)
/// - Position embeddings (FP32)
/// - Stack of TernaryBlocks
/// - Final normalization
/// - Language model head (ternary or tied embeddings)
///
/// # Architecture
/// ```text
/// tokens → embed → pos_embed → blocks[0..n] → final_norm → lm_head → logits
/// ```
///
/// # Example
/// ```no_run
/// use sds_quantization::transformer::{TernaryModel, TernaryModelConfig};
/// use ndarray::Array2;
///
/// let config = TernaryModelConfig::gpt2_small();
/// // Model would be created from checkpoint weights
/// // let model = TernaryModel::from_weights(..., config);
/// ```
#[derive(Debug)]
pub struct TernaryModel {
    /// Configuration
    config: TernaryModelConfig,
    /// Token embeddings [vocab_size, d_model]
    token_embeddings: Array2<f32>,
    /// Position embeddings [max_seq_len, d_model]
    position_embeddings: Array2<f32>,
    /// Transformer blocks
    blocks: Vec<TernaryBlock>,
    /// Final layer normalization
    final_norm: Norm,
    /// Language model head (None if tied with embeddings)
    lm_head: Option<TernaryLinear>,
}

impl TernaryModel {
    /// Create a model with provided weights
    ///
    /// This is the main constructor used when loading from a checkpoint.
    ///
    /// # Arguments
    /// * `token_embeddings` - Token embedding matrix [vocab_size, d_model]
    /// * `position_embeddings` - Position embedding matrix [max_seq_len, d_model]
    /// * `blocks` - Pre-constructed transformer blocks
    /// * `final_norm_weight` - Final norm weight
    /// * `final_norm_bias` - Final norm bias (for LayerNorm)
    /// * `lm_head_weights` - LM head weights (None if tied)
    /// * `config` - Model configuration
    pub fn new(
        token_embeddings: Array2<f32>,
        position_embeddings: Array2<f32>,
        blocks: Vec<TernaryBlock>,
        final_norm_weight: Option<Array1<f32>>,
        final_norm_bias: Option<Array1<f32>>,
        lm_head_weights: Option<Array2<f32>>,
        config: TernaryModelConfig,
    ) -> Self {
        assert_eq!(
            token_embeddings.nrows(),
            config.vocab_size,
            "Token embedding vocab size mismatch"
        );
        assert_eq!(
            token_embeddings.ncols(),
            config.d_model,
            "Token embedding dimension mismatch"
        );
        assert!(
            position_embeddings.nrows() >= config.max_seq_len,
            "Position embeddings too short"
        );
        assert_eq!(blocks.len(), config.n_layers, "Block count mismatch");

        // Create final norm
        let final_norm = match config.norm_type {
            NormType::RMSNorm => {
                let w = final_norm_weight.unwrap_or_else(|| Array1::ones(config.d_model));
                Norm::rms(w, config.norm_eps)
            }
            NormType::LayerNorm => {
                let w = final_norm_weight.unwrap_or_else(|| Array1::ones(config.d_model));
                let b = final_norm_bias.unwrap_or_else(|| Array1::zeros(config.d_model));
                Norm::layer(w, b, config.norm_eps)
            }
        };

        // Create LM head
        let lm_head = if config.tie_embeddings {
            None // Will use transposed token embeddings
        } else {
            lm_head_weights.map(|w| {
                TernaryLinear::from_fp32(w, config.ternary_method, Some("lm_head".to_string()))
            })
        };

        Self {
            config,
            token_embeddings,
            position_embeddings,
            blocks,
            final_norm,
            lm_head,
        }
    }

    /// Get model configuration
    pub fn config(&self) -> &TernaryModelConfig {
        &self.config
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Get model dimension
    pub fn d_model(&self) -> usize {
        self.config.d_model
    }

    /// Get number of layers
    pub fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    /// Compute total memory usage in bytes
    pub fn memory_bytes(&self) -> usize {
        let embedding_bytes = (self.token_embeddings.len() + self.position_embeddings.len()) * 4;
        let block_bytes: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        let head_bytes = self.lm_head.as_ref().map(|h| h.memory_bytes()).unwrap_or(0);

        embedding_bytes + block_bytes + head_bytes
    }

    /// Compute average sparsity across all ternary weights
    pub fn average_sparsity(&self) -> f32 {
        if self.blocks.is_empty() {
            return 0.0;
        }
        let total: f32 = self.blocks.iter().map(|b| b.average_sparsity()).sum();
        total / self.blocks.len() as f32
    }

    /// Embed token IDs to hidden states
    ///
    /// # Arguments
    /// * `token_ids` - Token indices [batch_size, seq_len]
    ///
    /// # Returns
    /// Hidden states [batch_size * seq_len, d_model]
    pub fn embed(&self, token_ids: &[Vec<u32>]) -> Array2<f32> {
        let batch_size = token_ids.len();
        let seq_len = token_ids[0].len();
        let d_model = self.config.d_model;

        let mut hidden = Array2::zeros((batch_size * seq_len, d_model));

        for (b, tokens) in token_ids.iter().enumerate() {
            for (t, &token_id) in tokens.iter().enumerate() {
                let idx = b * seq_len + t;
                let token_id = token_id as usize;

                // Token embedding
                for d in 0..d_model {
                    hidden[[idx, d]] = self.token_embeddings[[token_id, d]];
                }

                // Add position embedding
                for d in 0..d_model {
                    hidden[[idx, d]] += self.position_embeddings[[t, d]];
                }
            }
        }

        hidden
    }

    /// Compute logits from hidden states
    ///
    /// # Arguments
    /// * `hidden_states` - Hidden states [batch * seq_len, d_model]
    ///
    /// # Returns
    /// Logits [batch * seq_len, vocab_size]
    pub fn compute_logits(&self, hidden_states: &Array2<f32>) -> Array2<f32> {
        let normalized = self.final_norm.forward(hidden_states);

        if let Some(ref lm_head) = self.lm_head {
            // Use ternary LM head
            lm_head.forward(&normalized)
        } else {
            // Tied embeddings: logits = hidden @ embed^T
            normalized.dot(&self.token_embeddings.t())
        }
    }

    /// Forward pass through all transformer blocks
    ///
    /// # Arguments
    /// * `hidden_states` - Input hidden states [batch * seq_len, d_model]
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length
    ///
    /// # Returns
    /// Output hidden states [batch * seq_len, d_model]
    pub fn forward_blocks(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let mut hidden = hidden_states.clone();

        for block in &self.blocks {
            hidden = block.forward(&hidden, batch_size, seq_len);
        }

        hidden
    }

    /// Forward pass with causal attention
    pub fn forward_blocks_causal(
        &self,
        hidden_states: &Array2<f32>,
        batch_size: usize,
        seq_len: usize,
    ) -> Array2<f32> {
        let mut hidden = hidden_states.clone();

        for block in &self.blocks {
            hidden = block.forward_causal(&hidden, batch_size, seq_len);
        }

        hidden
    }

    /// Full forward pass from tokens to logits
    ///
    /// # Arguments
    /// * `token_ids` - Token indices [batch_size][seq_len]
    ///
    /// # Returns
    /// Logits [batch * seq_len, vocab_size]
    pub fn forward(&self, token_ids: &[Vec<u32>]) -> Array2<f32> {
        let batch_size = token_ids.len();
        let seq_len = token_ids[0].len();

        // Embed tokens
        let hidden = self.embed(token_ids);

        // Forward through blocks
        let hidden = self.forward_blocks(&hidden, batch_size, seq_len);

        // Compute logits
        self.compute_logits(&hidden)
    }

    /// Forward pass with causal attention (for autoregressive generation)
    pub fn forward_causal(&self, token_ids: &[Vec<u32>]) -> Array2<f32> {
        let batch_size = token_ids.len();
        let seq_len = token_ids[0].len();

        let hidden = self.embed(token_ids);
        let hidden = self.forward_blocks_causal(&hidden, batch_size, seq_len);
        self.compute_logits(&hidden)
    }

    /// Get the next token logits (for generation)
    ///
    /// Returns logits for the last position only.
    ///
    /// # Arguments
    /// * `token_ids` - Token indices [batch_size][seq_len]
    ///
    /// # Returns
    /// Logits [batch_size, vocab_size]
    pub fn get_next_token_logits(&self, token_ids: &[Vec<u32>]) -> Array2<f32> {
        let batch_size = token_ids.len();
        let seq_len = token_ids[0].len();

        // Get full logits
        let all_logits = self.forward_causal(token_ids);

        // Extract last position for each batch
        let mut last_logits = Array2::zeros((batch_size, self.config.vocab_size));
        for b in 0..batch_size {
            let last_idx = b * seq_len + (seq_len - 1);
            for v in 0..self.config.vocab_size {
                last_logits[[b, v]] = all_logits[[last_idx, v]];
            }
        }

        last_logits
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn create_test_block_weights(d_model: usize, intermediate: usize) -> (
        Array2<f32>, Array2<f32>, Array2<f32>, Array2<f32>,
        Array2<f32>, Array2<f32>,
    ) {
        let q = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
        });
        let k = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
        });
        let v = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
        });
        let o = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
        });
        let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
            ((i * 31 + j * 3) % 100) as f32 / 100.0 - 0.5
        });
        let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
            ((i * 37 + j * 2) % 100) as f32 / 100.0 - 0.5
        });

        (q, k, v, o, up, down)
    }

    #[test]
    fn test_norm_wrapper() {
        let d_model = 64;
        let x = Array2::from_shape_fn((4, d_model), |(i, j)| (i + j) as f32 * 0.1);

        let rms = Norm::rms_ones(d_model, 1e-6);
        let out = rms.forward(&x);
        assert_eq!(out.shape(), &[4, d_model]);

        let layer = Norm::layer_default(d_model, 1e-5);
        let out = layer.forward(&x);
        assert_eq!(out.shape(), &[4, d_model]);
    }

    #[test]
    fn test_block_config() {
        let config = TernaryBlockConfig::gpt2_small();
        assert_eq!(config.d_model, 768);
        assert_eq!(config.n_heads, 12);
        assert_eq!(config.intermediate_size, 3072);
        assert!(matches!(config.norm_type, NormType::LayerNorm));
        assert!(matches!(config.ffn_type, FFNType::Standard));
    }

    #[test]
    fn test_block_standard_creation() {
        let d_model = 64;
        let n_heads = 4;
        let intermediate = 256;

        let config = TernaryBlockConfig::new(d_model, n_heads, intermediate)
            .with_norm_type(NormType::LayerNorm)
            .with_ffn_type(FFNType::Standard);

        let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);

        let block = TernaryBlock::standard(
            q, k, v, o, up, down,
            None, None, None, None,
            config,
        );

        assert_eq!(block.d_model(), d_model);
    }

    #[test]
    fn test_block_forward_shape() {
        let d_model = 64;
        let n_heads = 4;
        let intermediate = 256;
        let batch_size = 2;
        let seq_len = 8;

        let config = TernaryBlockConfig::new(d_model, n_heads, intermediate);
        let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);

        let block = TernaryBlock::standard(
            q, k, v, o, up, down,
            None, None, None, None,
            config,
        );

        let x = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = block.forward(&x, batch_size, seq_len);
        assert_eq!(output.shape(), &[batch_size * seq_len, d_model]);
    }

    #[test]
    fn test_block_forward_produces_finite() {
        let d_model = 64;
        let n_heads = 4;
        let intermediate = 256;
        let batch_size = 2;
        let seq_len = 8;

        let config = TernaryBlockConfig::new(d_model, n_heads, intermediate);
        let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);

        let block = TernaryBlock::standard(
            q, k, v, o, up, down,
            None, None, None, None,
            config,
        );

        let x = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = block.forward(&x, batch_size, seq_len);

        for &v in output.iter() {
            assert!(v.is_finite(), "Output contains non-finite value: {}", v);
        }
    }

    #[test]
    fn test_block_causal_forward() {
        let d_model = 64;
        let n_heads = 4;
        let intermediate = 256;
        let batch_size = 2;
        let seq_len = 8;

        let config = TernaryBlockConfig::new(d_model, n_heads, intermediate);
        let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);

        let block = TernaryBlock::standard(
            q, k, v, o, up, down,
            None, None, None, None,
            config,
        );

        let x = Array2::from_shape_fn((batch_size * seq_len, d_model), |(i, j)| {
            (i + j) as f32 * 0.01
        });

        let output = block.forward_causal(&x, batch_size, seq_len);
        assert_eq!(output.shape(), &[batch_size * seq_len, d_model]);
    }

    #[test]
    fn test_model_config() {
        let config = TernaryModelConfig::gpt2_small();
        assert_eq!(config.vocab_size, 50257);
        assert_eq!(config.d_model, 768);
        assert_eq!(config.n_layers, 12);
        assert_eq!(config.n_heads, 12);
        assert!(config.tie_embeddings);
    }

    #[test]
    fn test_model_embed() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        // Create minimal model for testing
        let token_emb = Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        // Create blocks
        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        // Test embedding
        let token_ids = vec![vec![1u32, 2, 3, 4]];
        let embedded = model.embed(&token_ids);
        assert_eq!(embedded.shape(), &[4, d_model]);
    }

    #[test]
    fn test_model_forward() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        let token_emb = Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        // Forward pass
        let token_ids = vec![vec![1u32, 2, 3, 4]];
        let logits = model.forward(&token_ids);
        assert_eq!(logits.shape(), &[4, vocab_size]);
    }

    #[test]
    fn test_model_forward_produces_finite() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        let token_emb = Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        let token_ids = vec![vec![1u32, 2, 3, 4]];
        let logits = model.forward(&token_ids);

        for &v in logits.iter() {
            assert!(v.is_finite(), "Logits contain non-finite value: {}", v);
        }
    }

    #[test]
    fn test_model_causal_forward() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        let token_emb = Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        let token_ids = vec![vec![1u32, 2, 3, 4]];
        let logits = model.forward_causal(&token_ids);
        assert_eq!(logits.shape(), &[4, vocab_size]);
    }

    #[test]
    fn test_model_next_token_logits() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        let token_emb = Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        // Single batch, multiple tokens
        let token_ids = vec![vec![1u32, 2, 3, 4]];
        let next_logits = model.get_next_token_logits(&token_ids);
        assert_eq!(next_logits.shape(), &[1, vocab_size]);

        // Multiple batches
        let token_ids = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
        let next_logits = model.get_next_token_logits(&token_ids);
        assert_eq!(next_logits.shape(), &[2, vocab_size]);
    }

    #[test]
    fn test_model_memory_bytes() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size, d_model, n_layers, n_heads, intermediate, max_seq_len,
        ).with_tie_embeddings(true);

        let token_emb = Array2::zeros((vocab_size, d_model));
        let pos_emb = Array2::zeros((max_seq_len, d_model));

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let (q, k, v, o, up, down) = create_test_block_weights(d_model, intermediate);
            blocks.push(TernaryBlock::standard(
                q, k, v, o, up, down,
                None, None, None, None,
                block_config.clone(),
            ));
        }

        let model = TernaryModel::new(
            token_emb, pos_emb, blocks,
            None, None, None,
            config,
        );

        let bytes = model.memory_bytes();
        assert!(bytes > 0);
    }
}
