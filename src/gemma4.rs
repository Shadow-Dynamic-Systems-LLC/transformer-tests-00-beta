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

use ndarray::{s, Array1, Array2, Axis};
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, PartialEq)]
pub enum Gemma4Activation {
    Silu,
    GeluPytorchTanh,
}

impl Gemma4Activation {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "silu" => Some(Self::Silu),
            "gelu_pytorch_tanh" => Some(Self::GeluPytorchTanh),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4RopeConfig {
    pub theta: f32,
    pub partial_rotary_factor: f32,
    /// HF `rope_type == "proportional"`: rotate `partial_dim` dims but compute
    /// inverse frequencies against the full `head_dim`. Gemma4 full-attention
    /// layers use this; sliding-attention layers use the default (`false`).
    pub proportional: bool,
}

impl Gemma4RopeConfig {
    pub fn full_default() -> Self {
        Self {
            theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            proportional: true,
        }
    }

    pub fn new(theta: f32, partial_rotary_factor: f32) -> Self {
        Self {
            theta,
            partial_rotary_factor: partial_rotary_factor.clamp(0.0, 1.0),
            proportional: false,
        }
    }

    pub fn partial_dim(&self, head_dim: usize) -> usize {
        let mut partial = (head_dim as f32 * self.partial_rotary_factor).floor() as usize;
        if partial == 0 {
            return 0;
        }
        if !partial.is_multiple_of(2) {
            partial -= 1;
        }
        partial.min(head_dim)
    }
}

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
    pub hidden_size_per_layer_input: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub enable_moe_block: bool,
    pub attention_k_eq_v: bool,
    pub hidden_activation: Gemma4Activation,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub final_logit_softcap: Option<f32>,
    /// Sliding-window size (tokens).
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    /// Legacy RoPE base frequency (kept for compatibility).
    pub rope_theta: f32,
    pub sliding_rope: Gemma4RopeConfig,
    pub full_rope: Gemma4RopeConfig,
    pub layer_types: Vec<LayerType>,
    pub vocab_size_per_layer_input: usize,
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

        let num_experts = Self::parse_optional_usize(&root, "num_experts")?.unwrap_or(0);

        let tc = root
            .get("text_config")
            .ok_or("missing field: text_config")?;

        let hidden_size = Self::parse_usize(tc, "hidden_size")?;
        let num_hidden_layers = Self::parse_usize(tc, "num_hidden_layers")?;
        let num_attention_heads = Self::parse_usize(tc, "num_attention_heads")?;
        let num_key_value_heads = Self::parse_usize(tc, "num_key_value_heads")?;
        let num_global_key_value_heads =
            Self::parse_optional_usize(tc, "num_global_key_value_heads")?
                .unwrap_or(num_key_value_heads);
        let head_dim = Self::parse_usize(tc, "head_dim")?;
        let global_head_dim = Self::parse_usize(tc, "global_head_dim")?;
        let intermediate_size = Self::parse_usize(tc, "intermediate_size")?;
        let moe_intermediate_size = if tc.get("moe_intermediate_size").is_some() {
            Self::parse_optional_usize(tc, "moe_intermediate_size")?
        } else {
            Self::parse_optional_usize(tc, "expert_intermediate_size")?
        }
        .unwrap_or(0);
        let text_num_experts = Self::parse_optional_usize(tc, "num_experts")?.unwrap_or(0);
        let top_k_experts = Self::parse_optional_usize(tc, "top_k_experts")?.unwrap_or(0);
        let sliding_window = Self::parse_usize(tc, "sliding_window")?;
        let vocab_size = Self::parse_usize(tc, "vocab_size")?;
        let vocab_size_per_layer_input =
            Self::parse_optional_usize(tc, "vocab_size_per_layer_input")?.unwrap_or(vocab_size);
        let attention_k_eq_v = tc
            .get("attention_k_eq_v")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let use_double_wide_mlp = tc
            .get("use_double_wide_mlp")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hidden_size_per_layer_input =
            Self::parse_optional_usize(tc, "hidden_size_per_layer_input")?.unwrap_or(hidden_size);
        let num_kv_shared_layers =
            Self::parse_optional_usize(tc, "num_kv_shared_layers")?.unwrap_or(0);
        let final_logit_softcap = Self::parse_optional_f32(tc, "final_logit_softcapping")?;
        let enable_moe_block = tc
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let hidden_activation = tc
            .get("hidden_activation")
            .and_then(|v| v.as_str())
            .and_then(Gemma4Activation::parse)
            .unwrap_or(Gemma4Activation::Silu);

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

        let rope_parameters = tc.get("rope_parameters");
        let sliding_rope = Self::parse_rope_section(
            rope_parameters.and_then(|v| v.get("sliding_attention")),
            Gemma4RopeConfig::new(rope_theta, 1.0),
        );
        let full_rope = Self::parse_rope_section(
            rope_parameters.and_then(|v| v.get("full_attention")),
            Gemma4RopeConfig::full_default(),
        );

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

        if layer_types.len() != num_hidden_layers {
            return Err(format!(
                "layer_types length {} does not match num_hidden_layers {}",
                layer_types.len(),
                num_hidden_layers
            ));
        }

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
                hidden_size_per_layer_input,
                num_experts: if enable_moe_block {
                    text_num_experts
                } else {
                    0
                },
                top_k_experts: if enable_moe_block { top_k_experts } else { 0 },
                enable_moe_block,
                attention_k_eq_v,
                hidden_activation,
                num_kv_shared_layers,
                use_double_wide_mlp,
                final_logit_softcap,
                sliding_window,
                rms_norm_eps,
                rope_theta,
                sliding_rope,
                full_rope,
                layer_types,
                vocab_size_per_layer_input,
                vocab_size,
                tie_word_embeddings,
            },
            num_experts: if enable_moe_block { num_experts } else { 0 },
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

    fn parse_optional_usize(obj: &Value, field: &str) -> Result<Option<usize>, String> {
        match obj.get(field) {
            None => Ok(None),
            Some(v) if v.is_null() => Ok(None),
            Some(v) => v
                .as_u64()
                .map(|value| Some(value as usize))
                .ok_or_else(|| format!("non-integer field: {}", field)),
        }
    }

    fn parse_optional_f32(obj: &Value, field: &str) -> Result<Option<f32>, String> {
        match obj.get(field) {
            None => Ok(None),
            Some(v) if v.is_null() => Ok(None),
            Some(v) => v
                .as_f64()
                .map(|value| Some(value as f32))
                .ok_or_else(|| format!("non-numeric field: {}", field)),
        }
    }

    fn parse_rope_section(section: Option<&Value>, fallback: Gemma4RopeConfig) -> Gemma4RopeConfig {
        let mut out = fallback;
        let Some(section) = section else {
            return out;
        };

        if let Some(theta) = section
            .get("theta")
            .and_then(|v| v.as_f64())
            .or_else(|| section.get("rope_theta").and_then(|v| v.as_f64()))
        {
            out.theta = theta as f32;
        }
        if let Some(partial) = section
            .get("partial_rotary_factor")
            .and_then(|v| v.as_f64())
            .or_else(|| section.get("factor").and_then(|v| v.as_f64()))
        {
            out.partial_rotary_factor = partial as f32;
        }
        if let Some(rope_type) = section.get("rope_type").and_then(|v| v.as_str()) {
            out.proportional = rope_type == "proportional";
        }

        out.partial_rotary_factor = out.partial_rotary_factor.clamp(0.0, 1.0);
        out
    }
}

impl Gemma4TextConfig {
    pub fn first_kv_shared_layer_idx(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        let first = self.first_kv_shared_layer_idx();
        layer_idx >= first && first > 0
    }

    pub fn should_store_full_length_kv(&self, layer_idx: usize, layer_type: LayerType) -> bool {
        let first = self.first_kv_shared_layer_idx();
        if self.is_kv_shared_layer(layer_idx) || first == 0 {
            return false;
        }

        let prev_layer_types = &self.layer_types[..first.min(self.layer_types.len())];
        let last_idx = prev_layer_types
            .iter()
            .rev()
            .position(|&other_type| other_type == layer_type)
            .map(|offset| prev_layer_types.len() - 1 - offset);

        matches!(last_idx, Some(idx) if layer_idx == idx)
    }

    pub fn mlp_intermediate_size(&self, layer_idx: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer_idx) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    pub fn attention_dims(&self, layer_type: LayerType) -> (usize, usize, usize) {
        match layer_type {
            LayerType::SlidingAttention => (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            ),
            LayerType::FullAttention => {
                let use_alternative_attention = self.attention_k_eq_v;
                let num_key_value_heads = if use_alternative_attention {
                    self.num_global_key_value_heads
                } else {
                    self.num_key_value_heads
                };
                (
                    self.num_attention_heads,
                    num_key_value_heads,
                    self.global_head_dim,
                )
            }
        }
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
    pub pre_ffn_norm_2: Option<Array1<f32>>,
    pub post_ffn_norm_1: Option<Array1<f32>>,
    pub post_ffn_norm_2: Option<Array1<f32>>,

    // Shared dense MLP (always active)
    pub mlp_gate: Array2<f32>,
    pub mlp_up: Array2<f32>,
    pub mlp_down: Array2<f32>,

    // MoE sparse path
    /// Router projection [n_experts, hidden_size]
    pub router_proj: Option<Array2<f32>>,
    /// Router input scale [hidden_size]
    pub router_scale: Option<Array1<f32>>,
    /// Per-expert output scale [n_experts]
    pub per_expert_scale: Option<Array1<f32>>,
    /// Stacked gate+up projections [n_experts, 2*moe_intermediate, hidden_size]
    /// Stored as [n_experts, 2*moe_intermediate * hidden_size] (flattened inner dims).
    /// Split at row `moe_intermediate` per expert to obtain gate and up.
    pub experts_gate_up: Option<Array2<f32>>,
    /// Stacked down projections [n_experts, hidden_size * moe_intermediate]
    pub experts_down: Option<Array2<f32>>,

    // Per-layer embedding branch
    pub per_layer_input_gate: Option<Array2<f32>>,
    pub per_layer_projection: Option<Array2<f32>>,
    pub post_per_layer_input_norm: Option<Array1<f32>>,

    // Cross-layer KV sharing
    pub is_kv_shared_layer: bool,
    pub store_full_length_kv: bool,
}

impl Gemma4LayerWeights {
    pub fn has_sparse_ffn(&self) -> bool {
        self.router_proj.is_some()
            && self.router_scale.is_some()
            && self.per_expert_scale.is_some()
            && self.experts_gate_up.is_some()
            && self.experts_down.is_some()
    }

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
    ) -> Option<Vec<(Array2<f32>, Array2<f32>)>> {
        let experts_gate_up = self.experts_gate_up.as_ref()?;
        let cols = experts_gate_up.ncols(); // 2*moe_intermediate * hidden
        assert_eq!(cols, 2 * moe_intermediate * hidden);

        Some(
            (0..n_experts)
                .map(|e| {
                    let row = experts_gate_up.row(e);
                    let gate_flat = row.slice(ndarray::s![..moe_intermediate * hidden]);
                    let up_flat = row.slice(ndarray::s![moe_intermediate * hidden..]);

                    let gate =
                        Array2::from_shape_vec((moe_intermediate, hidden), gate_flat.to_vec())
                            .expect("gate reshape");
                    let up = Array2::from_shape_vec((moe_intermediate, hidden), up_flat.to_vec())
                        .expect("up reshape");
                    (gate, up)
                })
                .collect(),
        )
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
    ) -> Option<Vec<Array2<f32>>> {
        let experts_down = self.experts_down.as_ref()?;
        let cols = experts_down.ncols(); // hidden * moe_intermediate
        assert_eq!(cols, hidden * moe_intermediate);

        Some(
            (0..n_experts)
                .map(|e| {
                    let row = experts_down.row(e);
                    Array2::from_shape_vec((hidden, moe_intermediate), row.to_vec())
                        .expect("down reshape")
                })
                .collect(),
        )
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

    is_kv_shared_layer: bool,
    store_full_length_kv: bool,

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
    pre_ffn_norm_2: Option<RMSNorm>,
    post_ffn_norm_1: Option<RMSNorm>,
    post_ffn_norm_2: Option<RMSNorm>,

    // Shared dense MLP
    mlp_gate: Array2<f32>,
    mlp_up: Array2<f32>,
    mlp_down: Array2<f32>,

    // MoE sparse FFN
    moe: Option<MoeSparseFFN>,

    // Per-layer embedding branch
    per_layer_input_gate: Option<Array2<f32>>,
    per_layer_projection: Option<Array2<f32>>,
    post_per_layer_input_norm: Option<RMSNorm>,

    activation: Gemma4Activation,
    rope_apply_dim: usize,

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

        let is_kv_shared_layer = weights.is_kv_shared_layer;
        let store_full_length_kv = weights.store_full_length_kv;

        // Choose n_heads/head_dim based on layer type
        let (n_heads, n_kv_heads, head_dim) = cfg.attention_dims(weights.layer_type);

        let sliding_window = match weights.layer_type {
            LayerType::SlidingAttention => Some(cfg.sliding_window),
            LayerType::FullAttention => None,
        };

        let g4_rope = match weights.layer_type {
            LayerType::SlidingAttention => cfg.sliding_rope.clone(),
            LayerType::FullAttention => cfg.full_rope.clone(),
        };
        let partial_dim = g4_rope.partial_dim(head_dim);
        // HF applies RoPE over the FULL head_dim with rotate_half pairing (i, i+head_dim/2),
        // expressing partial rotation by zero-padding inv_freq beyond `partial_dim/2` pairs
        // rather than rotating a contiguous prefix. Proportional layers derive frequencies
        // from the full head_dim (`_compute_proportional_rope_parameters`); since the
        // rotation width here is the full head_dim, the exponent denominator is head_dim
        // in both cases and only the count of non-zero frequency pairs differs.
        let (rope_apply_dim, rotary_pairs) = if g4_rope.proportional {
            (head_dim, partial_dim / 2)
        } else {
            (partial_dim, partial_dim / 2)
        };
        let rope_cfg = RoPEConfig::new(g4_rope.theta, rope_apply_dim, GEMMA4_ROPE_MAX_SEQ_LEN)
            .with_rotary_pairs(rotary_pairs);
        let rope_cache = RoPECache::new(&rope_cfg);

        // Create optional MoE sparse FFN.
        let moe = if cfg.enable_moe_block && weights.has_sparse_ffn() {
            let pairs = weights
                .split_experts_gate_up(cfg.num_experts, cfg.moe_intermediate_size, hidden_size)
                .unwrap();
            let downs = weights
                .split_experts_down(cfg.num_experts, cfg.moe_intermediate_size, hidden_size)
                .unwrap();
            let experts: Vec<MoeExpert> = pairs
                .into_iter()
                .zip(downs)
                .map(|((gate, up), down)| MoeExpert::new(gate, up, down))
                .collect();
            let router = MoeRouter::new(weights.router_proj.unwrap());
            Some(MoeSparseFFN::new_gemma4(
                router,
                experts,
                cfg.top_k_experts,
                weights.router_scale.unwrap(),
                weights.per_expert_scale.unwrap(),
                rms_norm_eps,
            ))
        } else {
            None
        };

        // Create normalization layers
        let input_layernorm = RMSNorm::new(weights.input_layernorm.clone(), rms_norm_eps);
        let post_attention_layernorm =
            RMSNorm::new(weights.post_attention_layernorm.clone(), rms_norm_eps);
        let pre_ffn_norm = RMSNorm::new(weights.pre_ffn_norm.clone(), rms_norm_eps);
        let post_ffn_norm = RMSNorm::new(weights.post_ffn_norm.clone(), rms_norm_eps);
        let pre_ffn_norm_2 = weights
            .pre_ffn_norm_2
            .map(|w| RMSNorm::new(w, rms_norm_eps));
        // HF applies `post_feedforward_layernorm_1` only inside the MoE branch,
        // so a dense (non-MoE) block must not retain it even if one is supplied.
        let post_ffn_norm_1 = if moe.is_some() {
            weights
                .post_ffn_norm_1
                .map(|w| RMSNorm::new(w, rms_norm_eps))
        } else {
            None
        };
        let post_ffn_norm_2 = weights
            .post_ffn_norm_2
            .map(|w| RMSNorm::new(w, rms_norm_eps));
        let post_per_layer_input_norm = weights
            .post_per_layer_input_norm
            .map(|w| RMSNorm::new(w, rms_norm_eps));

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
            is_kv_shared_layer,
            store_full_length_kv,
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
            per_layer_input_gate: weights.per_layer_input_gate,
            per_layer_projection: weights.per_layer_projection,
            post_per_layer_input_norm,
            mlp_gate: weights.mlp_gate,
            mlp_up: weights.mlp_up,
            mlp_down: weights.mlp_down,
            moe,
            activation: cfg.hidden_activation.clone(),
            rope_apply_dim,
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
        self.forward_with_context(input, None, &mut HashMap::new())
    }

    /// Forward pass with per-layer context inputs and shared KV states.
    pub fn forward_with_context(
        &self,
        input: &Array2<f32>,
        per_layer_input: Option<&Array2<f32>>,
        shared_kv_states: &mut HashMap<LayerType, (Array2<f32>, Array2<f32>)>,
    ) -> Array2<f32> {
        self.forward_cached(input, per_layer_input, shared_kv_states, None, 0)
    }

    /// Forward pass with an incremental KV cache.
    ///
    /// `input` rows are the tokens at absolute positions `pos_offset..`.
    /// `cache` is this layer's slot holding rotated/normed K and V for every
    /// token processed so far; non-shared layers append the new tokens to it
    /// and attend over the full history. KV-shared layers own no slot: they
    /// read the source layer's full cache from `shared_kv_states`, which the
    /// storing layer fills with its post-append history.
    pub fn forward_cached(
        &self,
        input: &Array2<f32>,
        per_layer_input: Option<&Array2<f32>>,
        shared_kv_states: &mut HashMap<LayerType, (Array2<f32>, Array2<f32>)>,
        cache: Option<&mut Option<(Array2<f32>, Array2<f32>)>>,
        pos_offset: usize,
    ) -> Array2<f32> {
        let mut x = input.clone();

        // 1. Attention sub-block
        let x_norm = self.input_layernorm.forward(&x);
        let mut attn_out = self.attention_forward(&x_norm, shared_kv_states, cache, pos_offset);
        attn_out = self.post_attention_layernorm.forward(&attn_out);
        x = x + attn_out;

        // 2. Dual FFN with the reference residual/norm order.
        let residual = x.clone();
        let shared_in = self.pre_ffn_norm.forward(&x);
        let mut shared_out = self.gated_mlp_ffn(&shared_in);
        if let Some(norm) = &self.post_ffn_norm_1 {
            shared_out = norm.forward(&shared_out);
        }

        let mut combined = shared_out;
        if let Some(moe) = &self.moe {
            if let Some(pre_norm_2) = &self.pre_ffn_norm_2 {
                let moe_in = pre_norm_2.forward(&residual);
                let mut moe_out = moe.forward(&moe_in);
                if let Some(post_norm_2) = &self.post_ffn_norm_2 {
                    moe_out = post_norm_2.forward(&moe_out);
                }
                combined += &moe_out;
            }
        }

        let combined = self.post_ffn_norm.forward(&combined);
        let mut combined = residual.clone() + combined;

        if let (Some(gate), Some(proj), Some(norm), Some(per_layer_input)) = (
            &self.per_layer_input_gate,
            &self.per_layer_projection,
            &self.post_per_layer_input_norm,
            per_layer_input,
        ) {
            if per_layer_input.ncols() == gate.nrows() {
                // HF feeds the full post-FFN layer output (`combined`) to the PLE
                // gate, not the pre-FFN residual.
                let mut ple = combined.dot(&gate.t());
                ple.mapv_inplace(|value| self.apply_activation(value));
                ple = &ple * per_layer_input;
                ple = ple.dot(&proj.t());
                ple = norm.forward(&ple);
                combined += &ple;
            }
        }

        combined * self.layer_scalar
    }

    /// Multi-head attention forward pass (FP32 implementation).
    fn attention_forward(
        &self,
        x_norm: &Array2<f32>,
        shared_kv_states: &mut HashMap<LayerType, (Array2<f32>, Array2<f32>)>,
        cache: Option<&mut Option<(Array2<f32>, Array2<f32>)>>,
        pos_offset: usize,
    ) -> Array2<f32> {
        let seq_len = x_norm.nrows();

        // Compute Q, K, V projections
        let q = x_norm.dot(&self.q_proj.t()); // [seq, n_heads * head_dim]
        let positions: Vec<usize> = (pos_offset..pos_offset + seq_len).collect();
        let q = self.apply_qk_norm(&q, &self.q_norm);
        let q = self.apply_rope_per_head(&q, self.n_heads, &positions);

        let (k, v) = if self.is_kv_shared_layer {
            if let Some((shared_k, shared_v)) = shared_kv_states.get(&self.layer_type) {
                (shared_k.clone(), shared_v.clone())
            } else {
                let raw_k = x_norm.dot(&self.k_proj.t());
                let raw_v = match &self.v_proj {
                    Some(v_proj) => x_norm.dot(&v_proj.t()),
                    None => raw_k.clone(),
                };
                let k = self.apply_qk_norm(&raw_k, &self.k_norm);
                let k = self.apply_rope_per_head(&k, self.n_kv_heads, &positions);
                let v = self.apply_rms_norm_no_scale(&raw_v);
                (k, v)
            }
        } else {
            let raw_k = x_norm.dot(&self.k_proj.t());
            let raw_v = match &self.v_proj {
                Some(v_proj) => x_norm.dot(&v_proj.t()),
                None => raw_k.clone(),
            };
            let k = self.apply_qk_norm(&raw_k, &self.k_norm);
            let k = self.apply_rope_per_head(&k, self.n_kv_heads, &positions);
            let v = self.apply_rms_norm_no_scale(&raw_v);
            // Prepend the cached history so K/V rows index absolute positions.
            let (k, v) = match cache {
                Some(slot) => {
                    let (k, v) = match slot.take() {
                        Some((ck, cv)) => (
                            ndarray::concatenate(Axis(0), &[ck.view(), k.view()])
                                .expect("kv cache column mismatch"),
                            ndarray::concatenate(Axis(0), &[cv.view(), v.view()])
                                .expect("kv cache column mismatch"),
                        ),
                        None => (k, v),
                    };
                    *slot = Some((k.clone(), v.clone()));
                    (k, v)
                }
                None => (k, v),
            };
            if self.store_full_length_kv {
                shared_kv_states.insert(self.layer_type, (k.clone(), v.clone()));
            }

            (k, v)
        };

        // k and v are already rotated and ready for attention.

        // Reshape for attention computation
        // Q: [seq, n_heads, head_dim]
        // K, V: [kv_len, n_kv_heads, head_dim]
        let kv_len = k.nrows();
        let q_reshaped = reshape_for_attention(&q, seq_len, self.n_heads, self.head_dim);
        let k_reshaped = reshape_for_attention(&k, kv_len, self.n_kv_heads, self.head_dim);
        let v_reshaped = reshape_for_attention(&v, kv_len, self.n_kv_heads, self.head_dim);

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
        let attn_out =
            self.scaled_dot_product_attention(&q_reshaped, &k_expanded, &v_expanded, pos_offset);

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
        if self.rope_apply_dim == 0 {
            return x.clone();
        }

        let mut output = x.clone();
        for h in 0..n_heads {
            let start = h * self.head_dim;
            let end = start + self.head_dim;
            let mut head = x.slice(ndarray::s![.., start..end]).to_owned();
            let partial = head.slice(s![.., 0..self.rope_apply_dim]).to_owned();
            let rotated = self.rope_cache.apply_2d(&partial, positions);
            for t in 0..head.nrows() {
                for d in 0..self.rope_apply_dim {
                    head[[t, d]] = rotated[[t, d]];
                }
            }
            output.slice_mut(ndarray::s![.., start..end]).assign(&head);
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

    /// Apply Gemma4 value RMS normalization (no affine scale) to attention projections.
    fn apply_rms_norm_no_scale(&self, qk: &Array2<f32>) -> Array2<f32> {
        let seq_len = qk.nrows();
        let head_dim = self.head_dim;
        let n_heads = qk.ncols() / head_dim;
        let mut output = Array2::zeros(qk.dim());

        for h in 0..n_heads {
            let start = h * head_dim;
            let end = start + head_dim;

            for s in 0..seq_len {
                let mut rms = 0.0f32;
                for d in start..end {
                    rms += qk[[s, d]] * qk[[s, d]];
                }
                rms = (rms / head_dim as f32 + self.rms_norm_eps).sqrt();

                for d in start..end {
                    output[[s, d]] = qk[[s, d]] / rms;
                }
            }
        }

        output
    }

    /// Scaled dot-product attention with optional sliding window mask.
    fn scaled_dot_product_attention(
        &self,
        q: &Array2<f32>,   // [q_len, n_heads * head_dim]
        k: &Array2<f32>,   // [kv_len, n_heads * head_dim]
        v: &Array2<f32>,   // [kv_len, n_heads * head_dim]
        pos_offset: usize, // absolute position of q row 0
    ) -> Array2<f32> {
        let total_dim = q.ncols();
        let head_dim = total_dim / self.n_heads;
        // Gemma4 uses attention scaling = 1.0 (HF `Gemma4TextAttention.scaling = 1.0`).
        // The score scale is instead absorbed by the per-head q_norm/k_norm RMSNorms,
        // so applying the classic 1/sqrt(head_dim) here would over-flatten the softmax.
        let scale = 1.0;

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
            let masked_scores = self.apply_attention_mask(&scores, pos_offset);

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
    ///
    /// `scores` is `[q_len, kv_len]`; query row `i` sits at absolute position
    /// `pos_offset + i`, key column `j` at absolute position `j`.
    fn apply_attention_mask(&self, scores: &Array2<f32>, pos_offset: usize) -> Array2<f32> {
        let (q_len, kv_len) = scores.dim();
        let mut masked = scores.clone();

        for row in 0..q_len {
            let i = pos_offset + row;
            for j in 0..kv_len {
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
                    masked[[row, j]] = f32::NEG_INFINITY;
                }
            }
        }

        masked
    }

    /// Gated FFN: down_proj(activation(gate_proj(x)) * up_proj(x))
    fn gated_mlp_ffn(&self, x: &Array2<f32>) -> Array2<f32> {
        let mut gate_val = x.dot(&self.mlp_gate.t());
        gate_val.mapv_inplace(|value| self.apply_activation(value));
        let up_val = x.dot(&self.mlp_up.t());
        (gate_val * up_val).dot(&self.mlp_down.t())
    }

    fn apply_activation(&self, value: f32) -> f32 {
        match self.activation {
            Gemma4Activation::Silu => silu(value),
            Gemma4Activation::GeluPytorchTanh => gelu_pytorch_tanh(value),
        }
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

    /// Whether this layer reuses another layer's KV instead of owning a cache.
    pub fn is_kv_shared_layer(&self) -> bool {
        self.is_kv_shared_layer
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

#[inline]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    let c = 0.7978845608; // sqrt(2/pi)
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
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

        let is_kv_shared_layer = self.config.text_config.is_kv_shared_layer(layer);
        let store_full_length_kv = self
            .config
            .text_config
            .should_store_full_length_kv(layer, layer_type);
        let (_n_heads, n_kv_heads, head_dim) = self.config.text_config.attention_dims(layer_type);
        let kv_rows = n_kv_heads * head_dim;

        // Attention projections
        let q_proj = self.load_2d(&format!(
            "model.language_model.layers.{}.self_attn.q_proj.weight",
            n
        ))?;
        let k_key = format!("model.language_model.layers.{}.self_attn.k_proj.weight", n);
        let k_proj = if self.has_tensor(&k_key) {
            self.load_2d(&k_key)?
        } else if is_kv_shared_layer {
            Array2::zeros((kv_rows, self.config.text_config.hidden_size))
        } else {
            return Err(LoadError::MissingWeight(k_key));
        };
        let v_proj = {
            let v_key = format!("model.language_model.layers.{}.self_attn.v_proj.weight", n);
            if self.config.text_config.attention_k_eq_v && layer_type == LayerType::FullAttention {
                None
            } else if self.has_tensor(&v_key) {
                Some(self.load_2d(&v_key)?)
            } else if is_kv_shared_layer {
                None
            } else {
                return Err(LoadError::MissingWeight(v_key));
            }
        };
        let o_proj = self.load_2d(&format!(
            "model.language_model.layers.{}.self_attn.o_proj.weight",
            n
        ))?;
        let q_norm = self.load_1d(&format!(
            "model.language_model.layers.{}.self_attn.q_norm.weight",
            n
        ))?;
        let k_norm_key = format!("model.language_model.layers.{}.self_attn.k_norm.weight", n);
        let k_norm = if self.has_tensor(&k_norm_key) {
            self.load_1d(&k_norm_key)?
        } else if is_kv_shared_layer {
            Array1::ones(head_dim)
        } else {
            return Err(LoadError::MissingWeight(k_norm_key));
        };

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
        let pre_ffn_norm_2 = self.load_optional_1d(&WeightNames::gemma4_pre_ffn_norm_2(n))?;
        let post_ffn_norm_1 = self.load_optional_1d(&WeightNames::gemma4_post_ffn_norm_1(n))?;
        let post_ffn_norm_2 = self.load_optional_1d(&WeightNames::gemma4_post_ffn_norm_2(n))?;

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
        let has_moe = self.config.text_config.enable_moe_block
            && self.config.text_config.num_experts > 0
            && self.config.text_config.moe_intermediate_size > 0
            && self.config.text_config.top_k_experts > 0;

        let (router_proj, router_scale, per_expert_scale, experts_gate_up, experts_down) =
            if has_moe {
                (
                    self.load_2d(&WeightNames::gemma4_router_proj(n)).ok(),
                    self.load_1d(&WeightNames::gemma4_router_scale(n)).ok(),
                    self.load_1d(&WeightNames::gemma4_per_expert_scale(n)).ok(),
                    self.load_2d(&WeightNames::gemma4_experts_gate_up(n)).ok(),
                    self.load_2d(&WeightNames::gemma4_experts_down(n)).ok(),
                )
            } else {
                (None, None, None, None, None)
            };

        let per_layer_input_gate = self.load_optional_2d(&format!(
            "model.language_model.layers.{}.per_layer_input_gate.weight",
            n
        ))?;
        let per_layer_projection = self.load_optional_2d(&format!(
            "model.language_model.layers.{}.per_layer_projection.weight",
            n
        ))?;
        let post_per_layer_input_norm = self.load_optional_1d(&format!(
            "model.language_model.layers.{}.post_per_layer_input_norm.weight",
            n
        ))?;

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
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
            is_kv_shared_layer,
            store_full_length_kv,
        })
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    pub fn load_embed_tokens_per_layer(&self) -> Result<Array2<f32>, LoadError> {
        self.load_2d("model.language_model.embed_tokens_per_layer.weight")
    }

    pub fn load_per_layer_model_projection(&self) -> Result<Array2<f32>, LoadError> {
        self.load_2d("model.language_model.per_layer_model_projection.weight")
    }

    pub fn load_per_layer_projection_norm(&self) -> Result<Array1<f32>, LoadError> {
        self.load_1d("model.language_model.per_layer_projection_norm.weight")
    }

    fn load_optional_1d(&self, name: &str) -> Result<Option<Array1<f32>>, LoadError> {
        match self.load_1d(name) {
            Ok(v) => Ok(Some(v)),
            Err(LoadError::MissingWeight(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn load_optional_2d(&self, name: &str) -> Result<Option<Array2<f32>>, LoadError> {
        match self.load_2d(name) {
            Ok(v) => Ok(Some(v)),
            Err(LoadError::MissingWeight(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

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
    use std::path::Path;

    const MINIMAL_JSON: &str = r#"{
        "num_experts": 4,
        "text_config": {
            "hidden_size": 8,
            "intermediate_size": 16,
            "moe_intermediate_size": 4,
            "hidden_size_per_layer_input": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": 2,
            "num_experts": 4,
            "top_k_experts": 2,
            "enable_moe_block": true,
            "attention_k_eq_v": false,
            "hidden_activation": "silu",
            "num_kv_shared_layers": 0,
            "final_logit_softcapping": null,
            "head_dim": 4,
            "global_head_dim": 4,
            "sliding_window": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "tie_word_embeddings": true,
            "rope_parameters": {
                "sliding_attention": {
                    "theta": 10000.0,
                    "partial_rotary_factor": 1.0
                },
                "full_attention": {
                    "theta": 1000000.0,
                    "partial_rotary_factor": 0.25
                }
            },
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
        assert_eq!(cfg.text_config.sliding_rope.theta, 10000.0);
        assert!((cfg.text_config.sliding_rope.partial_rotary_factor - 1.0).abs() < 1e-6);
        assert_eq!(cfg.text_config.full_rope.theta, 1_000_000.0);
        assert!((cfg.text_config.full_rope.partial_rotary_factor - 0.25).abs() < 1e-6);
        assert!(cfg.text_config.final_logit_softcap.is_none());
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
                "hidden_size_per_layer_input": 8,
                "num_attention_heads": 1, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
                "num_hidden_layers": 1, "num_experts": 1, "top_k_experts": 1,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "gelu_pytorch_tanh",
                "num_kv_shared_layers": 0,
                "head_dim": 8, "global_head_dim": 8, "sliding_window": 16,
                "rms_norm_eps": 1e-6, "vocab_size": 16, "tie_word_embeddings": false,
                "layer_types": ["unknown_type"]
            }
        }"#;
        assert!(Gemma4Config::from_json(bad).is_err());
    }

    #[test]
    fn test_layer_types_length_must_match_num_hidden_layers() {
        let bad = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 0,
                "final_logit_softcapping": null,
                "num_experts": 0,
                "top_k_experts": 0,
                "moe_intermediate_size": 0,
                "hidden_size_per_layer_input": 8,
                "vocab_size_per_layer_input": 32,
                "layer_types": ["sliding_attention"]
            }
        }"#;

        assert!(Gemma4Config::from_json(bad).is_err());
    }

    #[test]
    fn test_dense_checkpoint_fields_default() {
        let dense = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": true,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 0,
                "final_logit_softcapping": null,
                "num_experts": null,
                "top_k_experts": null,
                "moe_intermediate_size": null,
                "layer_types": ["full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(dense).expect("parse");
        assert_eq!(cfg.text_config.hidden_activation, Gemma4Activation::Silu);
        assert_eq!(cfg.text_config.num_experts, 0);
        assert_eq!(cfg.text_config.top_k_experts, 0);
        assert_eq!(cfg.text_config.moe_intermediate_size, 0);
        assert!(cfg.text_config.final_logit_softcap.is_none());
    }

    #[test]
    fn test_sparse_optional_fields_default_when_missing() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": true,
                "hidden_activation": "gelu_pytorch_tanh",
                "num_kv_shared_layers": 0,
                "layer_types": ["full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert_eq!(
            cfg.num_experts, 0,
            "missing top-level num_experts should default to 0"
        );
        assert_eq!(
            cfg.text_config.hidden_size_per_layer_input, cfg.text_config.hidden_size,
            "missing hidden_size_per_layer_input should default to hidden_size"
        );
    }

    #[test]
    fn test_sparse_parses_double_wide_mlp() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 4,
                "num_global_key_value_heads": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 2,
                "use_double_wide_mlp": true,
                "final_logit_softcapping": null,
                "num_experts": null,
                "top_k_experts": null,
                "moe_intermediate_size": null,
                "hidden_size_per_layer_input": 8,
                "vocab_size_per_layer_input": 32,
                "layer_types": ["sliding_attention","sliding_attention","full_attention","full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert!(cfg.text_config.use_double_wide_mlp);
        assert_eq!(cfg.text_config.mlp_intermediate_size(0), 16);
        assert_eq!(cfg.text_config.mlp_intermediate_size(1), 16);
        assert_eq!(cfg.text_config.mlp_intermediate_size(2), 32);
        assert_eq!(cfg.text_config.mlp_intermediate_size(3), 32);
    }

    #[test]
    fn test_sparse_defaults_double_wide_mlp_false() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 4,
                "num_global_key_value_heads": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 2,
                "final_logit_softcapping": null,
                "num_experts": null,
                "top_k_experts": null,
                "moe_intermediate_size": null,
                "hidden_size_per_layer_input": 8,
                "vocab_size_per_layer_input": 32,
                "layer_types": ["sliding_attention","sliding_attention","full_attention","full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert!(!cfg.text_config.use_double_wide_mlp);
        assert_eq!(
            cfg.text_config.mlp_intermediate_size(2),
            cfg.text_config.intermediate_size
        );
    }

    #[test]
    fn test_sparse_parses_final_logit_softcapping() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 0,
                "final_logit_softcapping": 12.5,
                "num_experts": null,
                "top_k_experts": null,
                "hidden_size_per_layer_input": 8,
                "vocab_size_per_layer_input": 32,
                "layer_types": ["full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert_eq!(cfg.text_config.final_logit_softcap, Some(12.5));
    }

    #[test]
    fn test_downloaded_gemma4_e2b_config_parses_expected_fields() {
        let path = Path::new("experiments/gemma-4-E2B-it/config.json");
        if !path.exists() {
            return;
        }

        let config_json = std::fs::read_to_string(path).expect("read downloaded config");
        let cfg = Gemma4Config::from_json(&config_json).expect("parse downloaded config");
        let tc = &cfg.text_config;

        assert!(tc.use_double_wide_mlp);
        assert!(!tc.attention_k_eq_v);
        assert_eq!(tc.final_logit_softcap, Some(30.0));
        assert_eq!(tc.num_kv_shared_layers, 20);
        assert_eq!(tc.first_kv_shared_layer_idx(), 15);
        assert_eq!(tc.layer_types.len(), 35);
        assert_eq!(tc.layer_types.first(), Some(&LayerType::SlidingAttention));
        assert_eq!(tc.layer_types.get(1), Some(&LayerType::SlidingAttention));
        assert_eq!(tc.hidden_size_per_layer_input, 256);
        assert_eq!(tc.vocab_size_per_layer_input, 262_144);
        assert_eq!(tc.vocab_size, 262_144);
    }

    #[test]
    fn test_sparse_missing_num_global_kv_heads_defaults_to_num_kv_heads() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 3,
                "num_hidden_layers": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": false,
                "attention_k_eq_v": false,
                "hidden_activation": "gelu_pytorch_tanh",
                "num_kv_shared_layers": 0,
                "final_logit_softcapping": null,
                "layer_types": ["full_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert_eq!(
            cfg.text_config.num_global_key_value_heads, cfg.text_config.num_key_value_heads,
            "missing num_global_key_value_heads should default to num_key_value_heads"
        );
    }

    #[test]
    fn test_sparse_moe_intermediate_falls_back_to_expert_field() {
        let sparse = r#"{
            "text_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "head_dim": 4,
                "global_head_dim": 4,
                "sliding_window": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "tie_word_embeddings": true,
                "enable_moe_block": true,
                "attention_k_eq_v": false,
                "hidden_activation": "silu",
                "num_kv_shared_layers": 0,
                "final_logit_softcapping": null,
                "num_experts": 4,
                "top_k_experts": 2,
                "expert_intermediate_size": 12,
                "layer_types": ["sliding_attention"]
            }
        }"#;

        let cfg = Gemma4Config::from_json(sparse).expect("parse");
        assert_eq!(cfg.text_config.moe_intermediate_size, 12);
    }

    #[test]
    fn test_non_moe_block_treats_post_ffn_norm_1_as_optional() {
        let hidden_size = 4;
        let n_heads = 2;
        let head_dim = hidden_size / n_heads;
        let config = Gemma4TextConfig {
            hidden_size,
            num_hidden_layers: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_heads,
            num_global_key_value_heads: n_heads,
            head_dim,
            global_head_dim: head_dim,
            intermediate_size: hidden_size,
            moe_intermediate_size: 0,
            hidden_size_per_layer_input: hidden_size,
            num_experts: 0,
            top_k_experts: 0,
            enable_moe_block: false,
            attention_k_eq_v: false,
            hidden_activation: Gemma4Activation::Silu,
            num_kv_shared_layers: 0,
            use_double_wide_mlp: false,
            final_logit_softcap: None,
            sliding_window: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            sliding_rope: Gemma4RopeConfig::new(10000.0, 1.0),
            full_rope: Gemma4RopeConfig::full_default(),
            layer_types: vec![LayerType::SlidingAttention],
            vocab_size_per_layer_input: hidden_size,
            vocab_size: hidden_size,
            tie_word_embeddings: true,
        };

        let weights = Gemma4LayerWeights {
            layer_idx: 0,
            layer_type: LayerType::SlidingAttention,
            q_proj: Array2::zeros((n_heads * head_dim, hidden_size)),
            k_proj: Array2::zeros((n_heads * head_dim, hidden_size)),
            v_proj: Some(Array2::zeros((n_heads * head_dim, hidden_size))),
            o_proj: Array2::zeros((hidden_size, n_heads * head_dim)),
            q_norm: Array1::ones(head_dim),
            k_norm: Array1::ones(head_dim),
            layer_scalar: 1.0,
            input_layernorm: Array1::ones(hidden_size),
            post_attention_layernorm: Array1::ones(hidden_size),
            pre_ffn_norm: Array1::ones(hidden_size),
            post_ffn_norm: Array1::ones(hidden_size),
            pre_ffn_norm_2: None,
            post_ffn_norm_1: Some(Array1::from_vec(vec![2.0; hidden_size])),
            post_ffn_norm_2: None,
            mlp_gate: Array2::from_elem((hidden_size, hidden_size), 0.0),
            mlp_up: Array2::from_elem((hidden_size, hidden_size), 0.0),
            mlp_down: Array2::from_elem((hidden_size, hidden_size), 0.0),
            router_proj: None,
            router_scale: None,
            per_expert_scale: None,
            experts_gate_up: None,
            experts_down: None,
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            is_kv_shared_layer: false,
            store_full_length_kv: false,
        };

        let block = Gemma4Block::from_weights(weights, &config);
        assert!(block.post_ffn_norm_1.is_none());
    }
}
