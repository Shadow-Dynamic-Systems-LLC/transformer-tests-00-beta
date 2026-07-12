//! Gemma 4 model configuration and weight loader
//!
//! # Config
//! Parses the `config.json` produced by Hugging Face `transformers` for the
//! `Gemma4ForConditionalGeneration` architecture.
//!
//! # Loader
//! `Gemma4Loader` opens a single-file `model.safetensors` and exposes
//! seek-based per-tensor loading, so the full 38 GB file is never held
//! in RAM simultaneously.
//!
//! # Actual weight layout (from file inspection)
//!
//! ```text
//! model.language_model.embed_tokens.weight          [262144, 2816]  BF16
//! model.language_model.norm.weight                  [2816]          BF16
//! model.language_model.layers.{n}.input_layernorm.weight            [2816]
//! model.language_model.layers.{n}.post_attention_layernorm.weight   [2816]
//! model.language_model.layers.{n}.pre_feedforward_layernorm.weight  [2816]  ← shared MLP
//! model.language_model.layers.{n}.post_feedforward_layernorm.weight [2816]
//! model.language_model.layers.{n}.pre_feedforward_layernorm_2.weight[2816]  ← MoE path
//! model.language_model.layers.{n}.post_feedforward_layernorm_2.weight[2816]
//! model.language_model.layers.{n}.post_feedforward_layernorm_1.weight[2816]
//! model.language_model.layers.{n}.layer_scalar                      [1]
//! model.language_model.layers.{n}.self_attn.q_proj.weight           [4096, 2816]  (sliding)
//!                                                                    [8192, 2816]  (full)
//! model.language_model.layers.{n}.self_attn.k_proj.weight           [2048, 2816]  (sliding)
//!                                                                    [1024, 2816]  (full)
//! model.language_model.layers.{n}.self_attn.v_proj.weight           [2048, 2816]  (sliding only)
//! model.language_model.layers.{n}.self_attn.o_proj.weight           [2816, 4096]  (sliding)
//!                                                                    [2816, 8192]  (full)
//! model.language_model.layers.{n}.self_attn.q_norm.weight           [256] or [512]
//! model.language_model.layers.{n}.self_attn.k_norm.weight           [256] or [512]
//! model.language_model.layers.{n}.mlp.gate_proj.weight              [2112, 2816]  ← shared
//! model.language_model.layers.{n}.mlp.up_proj.weight                [2112, 2816]
//! model.language_model.layers.{n}.mlp.down_proj.weight              [2816, 2112]
//! model.language_model.layers.{n}.router.proj.weight                [90, 2816]
//! model.language_model.layers.{n}.router.scale                      [2816]
//! model.language_model.layers.{n}.router.per_expert_scale           [90]
//! model.language_model.layers.{n}.experts.gate_up_proj              [90, 1408, 2816]
//! model.language_model.layers.{n}.experts.down_proj                 [90, 2816, 704]
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2};
use serde_json::Value;

use crate::moe::{MoeExpert, MoeRouter, MoeSparseFFN};
use crate::norms::RMSNorm;
use crate::rope::{RoPECache, RoPEConfig};
use crate::safetensors::{SafetensorsLoader, TensorInfo};
use crate::weight_loader::LoadError;

// ============================================================================
// Layer Type
// ============================================================================

/// Attention pattern for a transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// Sliding-window local attention (window size = 1024 for Gemma 4).
    SlidingAttention,
    /// Global full-sequence attention.
    FullAttention,
}

// ============================================================================
// Text Config
// ============================================================================

/// Configuration for the Gemma 4 text decoder.
#[derive(Debug, Clone)]
pub struct Gemma4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// KV heads for sliding-attention layers (GQA).
    pub num_key_value_heads: usize,
    /// KV heads for full-attention layers (global GQA).
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    /// Sliding-window size (tokens).
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    /// RoPE base frequency (theta). Defaults to 10000.0 when absent
    /// from `config.json`.
    pub rope_theta: f32,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
}

// ============================================================================
// Top-level Config
// ============================================================================

/// Top-level Gemma 4 model configuration (`config.json`).
#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub text_config: Gemma4TextConfig,
    /// Total number of MoE experts (mirrors `text_config.num_experts`).
    pub num_experts: usize,
}

impl Gemma4Config {
    /// Parse a Gemma 4 `config.json` string.
    ///
    /// # Errors
    /// Returns a descriptive `String` error if:
    /// - The JSON is malformed
    /// - Required fields are missing or have unexpected types
    /// - `layer_types` contains unknown strings
    pub fn from_json(json: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| format!("JSON parse error: {}", e))?;

        let num_experts = Self::parse_usize(&root, "num_experts")?;

        let tc = root
            .get("text_config")
            .ok_or("missing field: text_config")?;

        let hidden_size = Self::parse_usize(tc, "hidden_size")?;
        let num_hidden_layers = Self::parse_usize(tc, "num_hidden_layers")?;
        let num_attention_heads = Self::parse_usize(tc, "num_attention_heads")?;
        let num_key_value_heads = Self::parse_usize(tc, "num_key_value_heads")?;
        let num_global_key_value_heads = Self::parse_usize(tc, "num_global_key_value_heads")?;
        let head_dim = Self::parse_usize(tc, "head_dim")?;
        let global_head_dim = Self::parse_usize(tc, "global_head_dim")?;
        let intermediate_size = Self::parse_usize(tc, "intermediate_size")?;
        let moe_intermediate_size = Self::parse_usize(tc, "moe_intermediate_size")?;
        let text_num_experts = Self::parse_usize(tc, "num_experts")?;
        let top_k_experts = Self::parse_usize(tc, "top_k_experts")?;
        let sliding_window = Self::parse_usize(tc, "sliding_window")?;
        let vocab_size = Self::parse_usize(tc, "vocab_size")?;

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .ok_or("missing or non-numeric field: rms_norm_eps")? as f32;

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .ok_or("missing or non-boolean field: tie_word_embeddings")?;

        let rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;

        let layer_types_raw = tc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .ok_or("missing or non-array field: layer_types")?;

        let layer_types: Vec<LayerType> = layer_types_raw
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let s = v
                    .as_str()
                    .ok_or_else(|| format!("layer_types[{}] is not a string", i))?;
                match s {
                    "sliding_attention" => Ok(LayerType::SlidingAttention),
                    "full_attention" => Ok(LayerType::FullAttention),
                    other => Err(format!("unknown layer_type: '{}'", other)),
                }
            })
            .collect::<Result<Vec<_>, String>>()?;

        Ok(Self {
            text_config: Gemma4TextConfig {
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                num_key_value_heads,
                num_global_key_value_heads,
                head_dim,
                global_head_dim,
                intermediate_size,
                moe_intermediate_size,
                num_experts: text_num_experts,
                top_k_experts,
                sliding_window,
                rms_norm_eps,
                rope_theta,
                layer_types,
                vocab_size,
                tie_word_embeddings,
            },
            num_experts,
        })
    }

    /// Load from a `config.json` file on disk.
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read {}: {}", path.display(), e))?;
        Self::from_json(&json)
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    fn parse_usize(obj: &Value, field: &str) -> Result<usize, String> {
        obj.get(field)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| format!("missing or non-integer field: {}", field))
    }
}

// ============================================================================
// Layer weights (one layer's loaded tensors)
// ============================================================================

/// All weights for a single Gemma 4 transformer layer.
///
/// Loaded on demand by `Gemma4Loader::load_layer()`.
pub struct Gemma4LayerWeights {
    pub layer_idx: usize,
    pub layer_type: LayerType,

    // Attention
    pub q_proj: Array2<f32>,
    pub k_proj: Array2<f32>,
    /// None for full-attention layers (`attention_k_eq_v = true`).
    pub v_proj: Option<Array2<f32>>,
    pub o_proj: Array2<f32>,
    pub q_norm: Array1<f32>,
    pub k_norm: Array1<f32>,
    pub layer_scalar: f32,

    // Norms
    pub input_layernorm: Array1<f32>,
    pub post_attention_layernorm: Array1<f32>,
    pub pre_ffn_norm: Array1<f32>,
    pub post_ffn_norm: Array1<f32>,
    pub pre_ffn_norm_2: Array1<f32>,
    pub post_ffn_norm_1: Array1<f32>,
    pub post_ffn_norm_2: Array1<f32>,

    // Shared dense MLP (always active)
    pub mlp_gate: Array2<f32>,
    pub mlp_up: Array2<f32>,
    pub mlp_down: Array2<f32>,

    // MoE sparse path
    /// Router projection [n_experts, hidden_size]
    pub router_proj: Array2<f32>,
    /// Router input scale [hidden_size]
    pub router_scale: Array1<f32>,
    /// Per-expert output scale [n_experts]
    pub per_expert_scale: Array1<f32>,
    /// Stacked gate+up projections [n_experts, 2*moe_intermediate, hidden_size]
    /// Stored as [n_experts, 2*moe_intermediate * hidden_size] (flattened inner dims).
    /// Split at row `moe_intermediate` per expert to obtain gate and up.
    pub experts_gate_up: Array2<f32>,
    /// Stacked down projections [n_experts, hidden_size * moe_intermediate]
    pub experts_down: Array2<f32>,
}

impl Gemma4LayerWeights {
    /// Split `experts_gate_up` into per-expert (gate, up) weight pairs.
    ///
    /// `experts_gate_up` was stored with shape `[n_experts, 2*moe_intermediate * hidden]`
    /// (3-D `[n, 1408, 2816]` flattened to 2-D by `SafetensorsLoader`).
    /// This reconstructs the logical split.
    ///
    /// Returns `Vec<(gate [moe_intermediate, hidden], up [moe_intermediate, hidden])>`.
    pub fn split_experts_gate_up(
        &self,
        n_experts: usize,
        moe_intermediate: usize,
        hidden: usize,
    ) -> Vec<(Array2<f32>, Array2<f32>)> {
        let cols = self.experts_gate_up.ncols(); // 2*moe_intermediate * hidden
        assert_eq!(cols, 2 * moe_intermediate * hidden);

        (0..n_experts)
            .map(|e| {
                let row = self.experts_gate_up.row(e);
                let gate_flat = row.slice(ndarray::s![..moe_intermediate * hidden]);
                let up_flat = row.slice(ndarray::s![moe_intermediate * hidden..]);

                let gate = Array2::from_shape_vec((moe_intermediate, hidden), gate_flat.to_vec())
                    .expect("gate reshape");
                let up = Array2::from_shape_vec((moe_intermediate, hidden), up_flat.to_vec())
                    .expect("up reshape");
                (gate, up)
            })
            .collect()
    }

    /// Split `experts_down` into per-expert down weight matrices.
    ///
    /// `experts_down` was stored with shape `[n_experts, hidden * moe_intermediate]`
    /// (3-D `[n, 2816, 704]` flattened).
    ///
    /// Returns `Vec<Array2<f32>>` each with shape `[hidden, moe_intermediate]`.
    pub fn split_experts_down(
        &self,
        n_experts: usize,
        moe_intermediate: usize,
        hidden: usize,
    ) -> Vec<Array2<f32>> {
        let cols = self.experts_down.ncols(); // hidden * moe_intermediate
        assert_eq!(cols, hidden * moe_intermediate);

        (0..n_experts)
            .map(|e| {
                let row = self.experts_down.row(e);
                Array2::from_shape_vec((hidden, moe_intermediate), row.to_vec())
                    .expect("down reshape")
            })
            .collect()
    }
}

// ============================================================================
// Gemma4Block - Single Transformer Layer
// ============================================================================

/// A single Gemma 4 transformer layer implementing the dual FFN architecture.
///
/// # Architecture
/// 1. Attention sub-block with RMSNorm
/// 2. Dual FFN: shared dense + MoE sparse (parallel then summed)
///
/// # Forward Pass
/// ```text
/// # 1. Attention sub-block
/// x_norm   = rms_norm(x, input_layernorm)
/// attn_out = multi_head_attention_fp32(x_norm)
/// attn_out = rms_norm(attn_out, post_attn_norm)
/// x        = x + attn_out * layer_scalar
///
/// # 2. Dual FFN (shared dense + MoE sparse, parallel then summed)
/// shared_in  = rms_norm(x, pre_ffn_norm)
/// shared_out = gated_silu_ffn(shared_in, gate_proj, up_proj, down_proj)
/// shared_out = rms_norm(shared_out, post_ffn_norm)
///
/// moe_in  = rms_norm(x, pre_ffn_norm_2)
/// moe_out = sparse_moe(moe_in)
/// moe_out = rms_norm(moe_out, post_ffn_norm_2)
///
/// x = x + shared_out + moe_out
/// ```
pub struct Gemma4Block {
    // Basic properties
    layer_idx: usize,
    layer_type: LayerType,
    hidden_size: usize,

    // Attention configuration
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    rms_norm_eps: f32,
    layer_scalar: f32,

    // Attention weights
    q_proj: Array2<f32>,
    k_proj: Array2<f32>,
    v_proj: Option<Array2<f32>>,
    o_proj: Array2<f32>,
    q_norm: Array1<f32>,
    k_norm: Array1<f32>,

    // Normalization layers
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_ffn_norm: RMSNorm,
    post_ffn_norm: RMSNorm,
    pre_ffn_norm_2: RMSNorm,
    post_ffn_norm_1: RMSNorm,
    post_ffn_norm_2: RMSNorm,

    // Shared dense MLP
    mlp_gate: Array2<f32>,
    mlp_up: Array2<f32>,
    mlp_down: Array2<f32>,

    // MoE sparse FFN
    moe: MoeSparseFFN,

    // Rotary position embeddings (cos/sin cache sized to this layer's head_dim)
    rope_cache: RoPECache,
}

/// Maximum sequence length precomputed for Gemma4 RoPE tables.
const GEMMA4_ROPE_MAX_SEQ_LEN: usize = 8192;

impl Gemma4Block {
    /// Create a Gemma4Block from loaded weights and config.
    pub fn from_weights(weights: Gemma4LayerWeights, cfg: &Gemma4TextConfig) -> Self {
        let hidden_size = cfg.hidden_size;
        let rms_norm_eps = cfg.rms_norm_eps;

        // Choose n_heads/head_dim based on layer type
        let (n_heads, n_kv_heads, head_dim) = match weights.layer_type {
            LayerType::SlidingAttention => (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            ),
            LayerType::FullAttention => (
                cfg.num_attention_heads,
                cfg.num_global_key_value_heads,
                cfg.global_head_dim,
            ),
        };

        let sliding_window = match weights.layer_type {
            LayerType::SlidingAttention => Some(cfg.sliding_window),
            LayerType::FullAttention => None,
        };

        let rope_cfg = RoPEConfig::new(cfg.rope_theta, head_dim, GEMMA4_ROPE_MAX_SEQ_LEN);
        let rope_cache = RoPECache::new(&rope_cfg);

        // Create MoE sparse FFN first (since it needs to borrow weights)
        let pairs =
            weights.split_experts_gate_up(cfg.num_experts, cfg.moe_intermediate_size, hidden_size);
        let downs =
            weights.split_experts_down(cfg.num_experts, cfg.moe_intermediate_size, hidden_size);
        let experts: Vec<MoeExpert> = pairs
            .into_iter()
            .zip(downs)
            .map(|((gate, up), down)| MoeExpert::new(gate, up, down))
            .collect();
        let router = MoeRouter::new(weights.router_proj.clone());
        let moe = MoeSparseFFN::new_gemma4(
            router,
            experts,
            cfg.top_k_experts,
            weights.router_scale.clone(),
            weights.per_expert_scale.clone(),
            rms_norm_eps,
        );

        // Create normalization layers
        let input_layernorm = RMSNorm::new(weights.input_layernorm.clone(), rms_norm_eps);
        let post_attention_layernorm =
            RMSNorm::new(weights.post_attention_layernorm.clone(), rms_norm_eps);
        let pre_ffn_norm = RMSNorm::new(weights.pre_ffn_norm.clone(), rms_norm_eps);
        let post_ffn_norm = RMSNorm::new(weights.post_ffn_norm.clone(), rms_norm_eps);
        let pre_ffn_norm_2 = RMSNorm::new(weights.pre_ffn_norm_2.clone(), rms_norm_eps);
        let post_ffn_norm_1 = RMSNorm::new(weights.post_ffn_norm_1.clone(), rms_norm_eps);
        let post_ffn_norm_2 = RMSNorm::new(weights.post_ffn_norm_2.clone(), rms_norm_eps);

        Self {
            layer_idx: weights.layer_idx,
            layer_type: weights.layer_type,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            sliding_window,
            rms_norm_eps,
            layer_scalar: weights.layer_scalar,
            q_proj: weights.q_proj,
            k_proj: weights.k_proj,
            v_proj: weights.v_proj,
            o_proj: weights.o_proj,
            q_norm: weights.q_norm,
            k_norm: weights.k_norm,
            input_layernorm,
            post_attention_layernorm,
            pre_ffn_norm,
            post_ffn_norm,
            pre_ffn_norm_2,
            post_ffn_norm_1,
            post_ffn_norm_2,
            mlp_gate: weights.mlp_gate,
            mlp_up: weights.mlp_up,
            mlp_down: weights.mlp_down,
            moe,
            rope_cache,
        }
    }

    /// Forward pass through the transformer layer.
    ///
    /// # Arguments
    /// * `input` - Input tensor `[seq_len, hidden_size]`
    ///
    /// # Returns
    /// Output tensor `[seq_len, hidden_size]`
    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        let mut x = input.clone();

        // 1. Attention sub-block
        let x_norm = self.input_layernorm.forward(&x);
        let mut attn_out = self.attention_forward(&x_norm);
        attn_out = self.post_attention_layernorm.forward(&attn_out);
        x = x + attn_out;

        // 2. Dual FFN with the reference residual/norm order.
        let residual = x.clone();
        let shared_in = self.pre_ffn_norm.forward(&x);
        let mut shared_out = self.gated_silu_ffn(&shared_in);
        shared_out = self.post_ffn_norm_1.forward(&shared_out);

        let moe_in = self.pre_ffn_norm_2.forward(&residual);
        let mut moe_out = self.moe.forward(&moe_in);
        moe_out = self.post_ffn_norm_2.forward(&moe_out);

        let combined = self.post_ffn_norm.forward(&(shared_out + moe_out));
        (residual + combined) * self.layer_scalar
    }

    /// Multi-head attention forward pass (FP32 implementation).
    fn attention_forward(&self, x_norm: &Array2<f32>) -> Array2<f32> {
        let seq_len = x_norm.nrows();

        // Compute Q, K, V projections
        let q = x_norm.dot(&self.q_proj.t()); // [seq, n_heads * head_dim]
        let k = x_norm.dot(&self.k_proj.t()); // [seq, n_kv_heads * head_dim]
        let v = match &self.v_proj {
            Some(v_proj) => x_norm.dot(&v_proj.t()), // [seq, n_kv_heads * head_dim]
            None => k.clone(),                       // For FullAttention: K = V
        };

        // Apply Q/K normalization
        let q = self.apply_qk_norm(&q, &self.q_norm);
        let k = self.apply_qk_norm(&k, &self.k_norm);

        // Apply rotary position embeddings to Q and K (per head)
        let positions: Vec<usize> = (0..seq_len).collect();
        let q = self.apply_rope_per_head(&q, self.n_heads, &positions);
        let k = self.apply_rope_per_head(&k, self.n_kv_heads, &positions);

        // Reshape for attention computation
        // Q: [seq, n_heads, head_dim]
        // K, V: [seq, n_kv_heads, head_dim]
        let q_reshaped = reshape_for_attention(&q, seq_len, self.n_heads, self.head_dim);
        let k_reshaped = reshape_for_attention(&k, seq_len, self.n_kv_heads, self.head_dim);
        let v_reshaped = reshape_for_attention(&v, seq_len, self.n_kv_heads, self.head_dim);

        // Handle GQA: repeat KV heads if n_heads > n_kv_heads
        let kv_heads_per_q = self.n_heads / self.n_kv_heads;
        let k_expanded = if kv_heads_per_q > 1 {
            repeat_kv_heads(&k_reshaped, kv_heads_per_q, self.head_dim)
        } else {
            k_reshaped
        };
        let v_expanded = if kv_heads_per_q > 1 {
            repeat_kv_heads(&v_reshaped, kv_heads_per_q, self.head_dim)
        } else {
            v_reshaped
        };

        // Scaled dot-product attention
        let attn_out = self.scaled_dot_product_attention(&q_reshaped, &k_expanded, &v_expanded);

        // Reshape back and apply output projection
        let attn_flat = reshape_from_attention(&attn_out, seq_len, self.n_heads * self.head_dim);
        attn_flat.dot(&self.o_proj.t())
    }

    /// Apply RoPE to each head slice of a `[seq, n_heads * head_dim]` tensor.
    fn apply_rope_per_head(
        &self,
        x: &Array2<f32>,
        n_heads: usize,
        positions: &[usize],
    ) -> Array2<f32> {
        let mut output = x.clone();
        for h in 0..n_heads {
            let start = h * self.head_dim;
            let end = start + self.head_dim;
            let head = x.slice(ndarray::s![.., start..end]).to_owned();
            let rotated = self.rope_cache.apply_2d(&head, positions);
            output
                .slice_mut(ndarray::s![.., start..end])
                .assign(&rotated);
        }
        output
    }

    /// Apply Q/K normalization to attention projections.
    fn apply_qk_norm(&self, qk: &Array2<f32>, norm_weight: &Array1<f32>) -> Array2<f32> {
        let seq_len = qk.nrows();
        let head_dim = norm_weight.len();
        let n_heads = qk.ncols() / head_dim;

        let mut output = Array2::zeros(qk.dim());

        // Apply norm per head
        for h in 0..n_heads {
            let start = h * head_dim;
            let end = start + head_dim;

            for s in 0..seq_len {
                let mut rms = 0.0f32;
                for d in start..end {
                    rms += qk[[s, d]] * qk[[s, d]];
                }
                rms = (rms / head_dim as f32 + self.rms_norm_eps).sqrt();

                for (d, norm_d) in (start..end).zip(0..head_dim) {
                    output[[s, d]] = (qk[[s, d]] / rms) * norm_weight[norm_d];
                }
            }
        }

        output
    }

    /// Scaled dot-product attention with optional sliding window mask.
    fn scaled_dot_product_attention(
        &self,
        q: &Array2<f32>, // [seq, n_heads * head_dim]
        k: &Array2<f32>, // [seq, n_heads * head_dim]
        v: &Array2<f32>, // [seq, n_heads * head_dim]
    ) -> Array2<f32> {
        let _seq_len = q.nrows();
        let total_dim = q.ncols();
        let head_dim = total_dim / self.n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Process each head independently
        let mut outputs = Vec::with_capacity(self.n_heads);

        for h in 0..self.n_heads {
            let start = h * head_dim;
            let end = start + head_dim;

            // Extract Q, K, V for this head
            let q_h = q.slice(ndarray::s![.., start..end]);
            let k_h = k.slice(ndarray::s![.., start..end]);
            let v_h = v.slice(ndarray::s![.., start..end]);

            // Compute attention scores: Q @ K.T
            let scores = q_h.dot(&k_h.t()) * scale;

            // Apply causal mask and optional sliding window
            let masked_scores = self.apply_attention_mask(&scores);

            // Softmax
            let attn_weights = softmax_2d(&masked_scores);

            // Apply to values: attn @ V
            let head_out = attn_weights.dot(&v_h);
            outputs.push(head_out);
        }

        // Concatenate heads
        concat_heads(&outputs)
    }

    /// Apply causal mask and optional sliding window mask to attention scores.
    fn apply_attention_mask(&self, scores: &Array2<f32>) -> Array2<f32> {
        let seq_len = scores.nrows();
        let mut masked = scores.clone();

        for i in 0..seq_len {
            for j in 0..seq_len {
                // Causal mask: no attending to future positions
                let mut mask = j > i;

                // Sliding window mask: token i attends to the `window` most
                // recent tokens, i.e. j ∈ (i - window, i] (HF convention,
                // matching `TernaryAttention` in attention.rs)
                if !mask {
                    if let Some(window) = self.sliding_window {
                        if i - j >= window {
                            mask = true;
                        }
                    }
                }

                if mask {
                    masked[[i, j]] = f32::NEG_INFINITY;
                }
            }
        }

        masked
    }

    /// Gated SiLU FFN: down_proj(silu(gate_proj(x)) * up_proj(x))
    fn gated_silu_ffn(&self, x: &Array2<f32>) -> Array2<f32> {
        let gate_val = x.dot(&self.mlp_gate.t()).mapv(silu);
        let up_val = x.dot(&self.mlp_up.t());
        (gate_val * up_val).dot(&self.mlp_down.t())
    }

    // Accessor methods

    /// Get the layer index.
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    /// Get the layer type.
    pub fn layer_type(&self) -> LayerType {
        self.layer_type
    }

    /// Get the hidden size.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

/// SiLU activation function: x * sigmoid(x)
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Softmax over the last dimension of a 2D array
fn softmax_2d(x: &Array2<f32>) -> Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = Array2::zeros((rows, cols));

    for i in 0..rows {
        let row = x.row(i);
        let max_val = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut sum = 0.0f32;

        // Compute exp and sum
        for j in 0..cols {
            let exp_val = (row[j] - max_val).exp();
            output[[i, j]] = exp_val;
            sum += exp_val;
        }

        // Normalize
        if sum > 0.0 {
            for j in 0..cols {
                output[[i, j]] /= sum;
            }
        }
    }

    output
}

/// Reshape tensor from [seq, total_dim] to [seq, n_heads, head_dim] format for attention.
fn reshape_for_attention(
    x: &Array2<f32>,
    _seq_len: usize,
    _n_heads: usize,
    _head_dim: usize,
) -> Array2<f32> {
    // For simplicity, keep as [seq, n_heads * head_dim] but grouped by head
    x.clone()
}

/// Reshape tensor from [seq, n_heads, head_dim] back to [seq, total_dim].
fn reshape_from_attention(x: &Array2<f32>, _seq_len: usize, _total_dim: usize) -> Array2<f32> {
    x.clone()
}

/// Repeat KV heads for Group Query Attention.
///
/// Each KV head is repeated `repeat` times CONTIGUOUSLY, so query head `h`
/// maps to KV head `h / repeat` (HuggingFace `repeat_kv` convention). The
/// downstream attention slices per-head blocks of `head_dim` columns.
fn repeat_kv_heads(kv: &Array2<f32>, repeat: usize, head_dim: usize) -> Array2<f32> {
    if repeat == 1 {
        return kv.clone();
    }

    let seq_len = kv.nrows();
    let kv_dim = kv.ncols();
    let n_kv_heads = kv_dim / head_dim;

    let mut expanded = Array2::zeros((seq_len, kv_dim * repeat));
    for q_head in 0..n_kv_heads * repeat {
        let src_start = (q_head / repeat) * head_dim;
        let dst_start = q_head * head_dim;
        for s in 0..seq_len {
            for d in 0..head_dim {
                expanded[[s, dst_start + d]] = kv[[s, src_start + d]];
            }
        }
    }

    expanded
}

/// Concatenate attention head outputs.
fn concat_heads(heads: &[Array2<f32>]) -> Array2<f32> {
    if heads.is_empty() {
        panic!("Cannot concatenate empty heads");
    }

    let seq_len = heads[0].nrows();
    let head_dim = heads[0].ncols();
    let total_dim = heads.len() * head_dim;

    let mut output = Array2::zeros((seq_len, total_dim));

    for (h, head) in heads.iter().enumerate() {
        let start = h * head_dim;

        for s in 0..seq_len {
            for d in 0..head_dim {
                output[[s, start + d]] = head[[s, d]];
            }
        }
    }

    output
}

// ============================================================================
// Gemma4Loader
// ============================================================================

/// Seek-based loader for a Gemma 4 `model.safetensors` file.
///
/// Opens the file once, reads the header (small), then uses `seek()` for
/// each tensor so the full 38 GB is never in RAM simultaneously.
///
/// # Usage
/// ```no_run
/// use std::path::Path;
/// use sds_quantization::gemma4::{Gemma4Config, Gemma4Loader};
///
/// let model_dir = Path::new("/path/to/gemma-4-19b");
/// let loader = Gemma4Loader::open(model_dir).unwrap();
/// println!("tensors: {}", loader.n_tensors());
///
/// let layer0 = loader.load_layer(0).unwrap();
/// println!("q_proj shape: {:?}", layer0.q_proj.dim());
/// ```
pub struct Gemma4Loader {
    /// Path to the .safetensors file.
    path: PathBuf,
    /// Tensor header index from the file.
    index: HashMap<String, TensorInfo>,
    /// Byte offset where tensor data begins in the file.
    data_start: u64,
    /// Parsed model config.
    pub config: Gemma4Config,
}

impl Gemma4Loader {
    /// Open a Gemma 4 model directory.
    ///
    /// Expects:
    /// - `{dir}/config.json`
    /// - `{dir}/model.safetensors`  (single-shard; sharded not yet supported)
    pub fn open(dir: &Path) -> Result<Self, LoadError> {
        let config_path = dir.join("config.json");
        let sf_path = dir.join("model.safetensors");

        if !sf_path.exists() {
            return Err(LoadError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("model.safetensors not found in {}", dir.display()),
            )));
        }

        let config_json = std::fs::read_to_string(&config_path)?;
        let config = Gemma4Config::from_json(&config_json)
            .map_err(|e| LoadError::ParseError(format!("config.json: {}", e)))?;

        let index = SafetensorsLoader::inspect(&sf_path)?;
        let data_start = Self::compute_data_start(&sf_path)?;

        Ok(Self {
            path: sf_path,
            index,
            data_start,
            config,
        })
    }

    /// Number of tensors in the file (including vision tower).
    pub fn n_tensors(&self) -> usize {
        self.index.len()
    }

    /// Names of all tensors under the `model.language_model.` prefix.
    pub fn text_tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self
            .index
            .keys()
            .filter(|k| k.starts_with("model.language_model."))
            .map(|k| k.as_str())
            .collect();
        names.sort();
        names
    }

    /// Check that a tensor exists in the file.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Load the token embedding table `[vocab_size, hidden_size]`.
    pub fn load_embed_tokens(&self) -> Result<Array2<f32>, LoadError> {
        self.load_2d("model.language_model.embed_tokens.weight")
    }

    /// Load the final RMSNorm weight `[hidden_size]`.
    pub fn load_final_norm(&self) -> Result<Array1<f32>, LoadError> {
        self.load_1d("model.language_model.norm.weight")
    }

    /// Load all weights for one transformer layer.
    ///
    /// This seeks around the 38 GB file to load only the ~500 MB belonging
    /// to a single layer (30 tensors × ~16 MB each on average).
    pub fn load_layer(&self, layer: usize) -> Result<Gemma4LayerWeights, LoadError> {
        use crate::weight_loader::WeightNames;
        let n = layer;

        let layer_type = self
            .config
            .text_config
            .layer_types
            .get(layer)
            .copied()
            .ok_or_else(|| {
                LoadError::ParseError(format!(
                    "layer {} out of range (n_layers={})",
                    layer, self.config.text_config.num_hidden_layers
                ))
            })?;

        // Attention projections
        let q_proj = self.load_2d(&format!(
            "model.language_model.layers.{}.self_attn.q_proj.weight",
            n
        ))?;
        let k_proj = self.load_2d(&format!(
            "model.language_model.layers.{}.self_attn.k_proj.weight",
            n
        ))?;
        // Full-attention layers (attention_k_eq_v=true) share K and V — no v_proj tensor.
        let v_proj = match layer_type {
            LayerType::SlidingAttention => Some(self.load_2d(&format!(
                "model.language_model.layers.{}.self_attn.v_proj.weight",
                n
            ))?),
            LayerType::FullAttention => None,
        };
        let o_proj = self.load_2d(&format!(
            "model.language_model.layers.{}.self_attn.o_proj.weight",
            n
        ))?;
        let q_norm = self.load_1d(&format!(
            "model.language_model.layers.{}.self_attn.q_norm.weight",
            n
        ))?;
        let k_norm = self.load_1d(&format!(
            "model.language_model.layers.{}.self_attn.k_norm.weight",
            n
        ))?;

        // Layer scalar (shape [1])
        let scalar_key = WeightNames::gemma4_layer_scalar(n);
        let layer_scalar = self.load_1d(&scalar_key).map(|v| v[0]).unwrap_or(1.0);

        // Norms
        let input_layernorm = self.load_1d(&format!(
            "model.language_model.layers.{}.input_layernorm.weight",
            n
        ))?;
        let post_attention_layernorm = self.load_1d(&format!(
            "model.language_model.layers.{}.post_attention_layernorm.weight",
            n
        ))?;
        let pre_ffn_norm = self.load_1d(&WeightNames::gemma4_pre_ffn_norm(n))?;
        let post_ffn_norm = self.load_1d(&WeightNames::gemma4_post_ffn_norm(n))?;
        let pre_ffn_norm_2 = self.load_1d(&WeightNames::gemma4_pre_ffn_norm_2(n))?;
        let post_ffn_norm_1 = self.load_1d(&WeightNames::gemma4_post_ffn_norm_1(n))?;
        let post_ffn_norm_2 = self.load_1d(&WeightNames::gemma4_post_ffn_norm_2(n))?;

        // Shared dense MLP
        let mlp_gate = self.load_2d(&format!(
            "model.language_model.layers.{}.mlp.gate_proj.weight",
            n
        ))?;
        let mlp_up = self.load_2d(&format!(
            "model.language_model.layers.{}.mlp.up_proj.weight",
            n
        ))?;
        let mlp_down = self.load_2d(&format!(
            "model.language_model.layers.{}.mlp.down_proj.weight",
            n
        ))?;

        // MoE router
        let router_proj = self.load_2d(&WeightNames::gemma4_router_proj(n))?;
        let router_scale = self.load_1d(&WeightNames::gemma4_router_scale(n))?;
        let per_expert_scale = self.load_1d(&WeightNames::gemma4_per_expert_scale(n))?;

        // Stacked expert weights (3-D tensors flattened to 2-D by safetensors loader)
        let experts_gate_up = self.load_2d(&WeightNames::gemma4_experts_gate_up(n))?;
        let experts_down = self.load_2d(&WeightNames::gemma4_experts_down(n))?;

        Ok(Gemma4LayerWeights {
            layer_idx: layer,
            layer_type,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            layer_scalar,
            input_layernorm,
            post_attention_layernorm,
            pre_ffn_norm,
            post_ffn_norm,
            pre_ffn_norm_2,
            post_ffn_norm_1,
            post_ffn_norm_2,
            mlp_gate,
            mlp_up,
            mlp_down,
            router_proj,
            router_scale,
            per_expert_scale,
            experts_gate_up,
            experts_down,
        })
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    fn compute_data_start(path: &Path) -> Result<u64, LoadError> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut buf = [0u8; 8];
        f.read_exact(&mut buf)
            .map_err(|e| LoadError::ParseError(format!("read header length: {}", e)))?;
        let hlen = u64::from_le_bytes(buf);
        Ok(8 + hlen)
    }

    fn load_1d(&self, name: &str) -> Result<Array1<f32>, LoadError> {
        let info = self
            .index
            .get(name)
            .ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;

        let mut file = std::fs::File::open(&self.path)?;
        let bytes = crate::safetensors::read_tensor_bytes_pub(&mut file, info, self.data_start)?;
        let floats =
            crate::safetensors::bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;

        Ok(Array1::from_vec(floats))
    }

    fn load_2d(&self, name: &str) -> Result<Array2<f32>, LoadError> {
        let info = self
            .index
            .get(name)
            .ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;

        if info.shape.is_empty() {
            return Err(LoadError::ParseError(format!(
                "tensor {} is a scalar",
                name
            )));
        }

        let mut file = std::fs::File::open(&self.path)?;
        let bytes = crate::safetensors::read_tensor_bytes_pub(&mut file, info, self.data_start)?;
        let n = info.n_elements();
        let floats = crate::safetensors::bytes_to_f32_vec_pub(&bytes, info.dtype, n)?;

        // For 1-D tensors queried as 2-D, wrap as [n, 1]
        if info.shape.len() == 1 {
            return Array2::from_shape_vec((info.shape[0], 1), floats)
                .map_err(|e| LoadError::ParseError(format!("{}: reshape 1d→2d: {}", name, e)));
        }

        // Flatten any rank > 2 to [shape[0], rest]
        let rows = info.shape[0];
        let cols: usize = info.shape[1..].iter().product();
        Array2::from_shape_vec((rows, cols), floats)
            .map_err(|e| LoadError::ParseError(format!("{}: reshape: {}", name, e)))
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL_JSON: &str = r#"{
        "num_experts": 4,
        "text_config": {
            "hidden_size": 8,
            "intermediate_size": 16,
            "moe_intermediate_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": 2,
            "num_experts": 4,
            "top_k_experts": 2,
            "head_dim": 4,
            "global_head_dim": 4,
            "sliding_window": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "tie_word_embeddings": true,
            "layer_types": ["sliding_attention", "full_attention"]
        }
    }"#;

    #[test]
    fn test_minimal_parse() {
        let cfg = Gemma4Config::from_json(MINIMAL_JSON).expect("parse");
        assert_eq!(cfg.num_experts, 4);
        assert_eq!(cfg.text_config.num_hidden_layers, 2);
        assert_eq!(cfg.text_config.layer_types.len(), 2);
        assert!(matches!(
            cfg.text_config.layer_types[0],
            LayerType::SlidingAttention
        ));
        assert!(matches!(
            cfg.text_config.layer_types[1],
            LayerType::FullAttention
        ));
    }

    #[test]
    fn test_invalid_json() {
        assert!(Gemma4Config::from_json("not json").is_err());
    }

    #[test]
    fn test_unknown_layer_type() {
        let bad = r#"{
            "num_experts": 1,
            "text_config": {
                "hidden_size": 8, "intermediate_size": 8, "moe_intermediate_size": 4,
                "num_attention_heads": 1, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
                "num_hidden_layers": 1, "num_experts": 1, "top_k_experts": 1,
                "head_dim": 8, "global_head_dim": 8, "sliding_window": 16,
                "rms_norm_eps": 1e-6, "vocab_size": 16, "tie_word_embeddings": false,
                "layer_types": ["unknown_type"]
            }
        }"#;
        assert!(Gemma4Config::from_json(bad).is_err());
    }
}
