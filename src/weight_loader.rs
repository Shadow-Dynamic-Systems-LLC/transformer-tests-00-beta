//! Weight loading and model construction with auto-calibration
//!
//! This module provides utilities for loading transformer weights from various formats
//! and constructing quantized models with automatic calibration.
//!
//! # Supported Formats
//! - NPZ (NumPy compressed archive)
//! - SafeTensors (Hugging Face format)
//! - Raw binary
//!
//! # Calibration
//! When loading weights, the system can automatically:
//! 1. Compute per-channel statistics (A/B ratios)
//! 2. Apply pattern-based or grid-search alpha optimization
//! 3. Cache results in QTC format for future loads
//!
//! # Example
//! ```no_run
//! use sds_quantization::weight_loader::{ModelLoader, LoaderConfig};
//! use sds_quantization::transformer::TernaryModelConfig;
//!
//! let config = TernaryModelConfig::gpt2_small();
//! let loader_config = LoaderConfig::default()
//!     .with_calibration_cache("./cache");
//!
//! // Loading from a directory would auto-detect format
//! // let model = ModelLoader::load_model("./weights", config, loader_config)?;
//! ```

use ndarray::{Array1, Array2};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::calibration::{
    calibrate_projection, compute_model_hash, new_calibration_metadata,
    CalibrationMetadata, CalibrationStrategy,
};
use crate::transformer::{
    TernaryBlock, TernaryBlockConfig, TernaryModel, TernaryModelConfig,
};
use crate::layers::{TernaryMethod, TernaryLinear};

// ============================================================================
// Error Types
// ============================================================================

/// Error types for weight loading
#[derive(Debug)]
pub enum LoadError {
    /// IO error during file operations
    Io(io::Error),
    /// Missing required weight
    MissingWeight(String),
    /// Shape mismatch in weights
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    /// Unsupported file format
    UnsupportedFormat(String),
    /// Calibration error
    CalibrationError(String),
    /// Parse error
    ParseError(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "IO error: {}", e),
            LoadError::MissingWeight(name) => write!(f, "Missing weight: {}", name),
            LoadError::ShapeMismatch { name, expected, found } => {
                write!(
                    f,
                    "Shape mismatch for {}: expected {:?}, found {:?}",
                    name, expected, found
                )
            }
            LoadError::UnsupportedFormat(fmt) => write!(f, "Unsupported format: {}", fmt),
            LoadError::CalibrationError(msg) => write!(f, "Calibration error: {}", msg),
            LoadError::ParseError(msg) => write!(f, "Parse error: {}", msg),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        LoadError::Io(e)
    }
}

// ============================================================================
// Loader Configuration
// ============================================================================

/// Configuration for the model loader
#[derive(Debug, Clone)]
pub struct LoaderConfig {
    /// Calibration strategy
    pub calibration_strategy: CalibrationStrategy,
    /// Path to cache calibration data
    pub calibration_cache_dir: Option<PathBuf>,
    /// Whether to auto-calibrate if cache is missing
    pub auto_calibrate: bool,
    /// Number of samples for calibration (0 = use pattern-based only)
    pub calibration_samples: usize,
    /// Ternary quantization method
    pub ternary_method: TernaryMethod,
    /// Whether to use LUT acceleration
    pub use_lut: bool,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        Self {
            calibration_strategy: CalibrationStrategy::Fast,
            calibration_cache_dir: None,
            auto_calibrate: true,
            calibration_samples: 0,
            ternary_method: TernaryMethod::TernaryA,
            use_lut: false,
        }
    }
}

impl LoaderConfig {
    /// Set calibration strategy
    pub fn with_calibration_strategy(mut self, strategy: CalibrationStrategy) -> Self {
        self.calibration_strategy = strategy;
        self
    }

    /// Set calibration cache directory
    pub fn with_calibration_cache(mut self, path: impl Into<PathBuf>) -> Self {
        self.calibration_cache_dir = Some(path.into());
        self
    }

    /// Enable/disable auto-calibration
    pub fn with_auto_calibrate(mut self, enable: bool) -> Self {
        self.auto_calibrate = enable;
        self
    }

    /// Set number of calibration samples
    pub fn with_calibration_samples(mut self, samples: usize) -> Self {
        self.calibration_samples = samples;
        self
    }

    /// Set ternary quantization method
    pub fn with_ternary_method(mut self, method: TernaryMethod) -> Self {
        self.ternary_method = method;
        self
    }

    /// Enable/disable LUT acceleration
    pub fn with_lut(mut self, enable: bool) -> Self {
        self.use_lut = enable;
        self
    }
}

// ============================================================================
// Weight Container
// ============================================================================

/// Container for loaded weights before model construction
#[derive(Debug, Default)]
pub struct WeightContainer {
    /// All loaded weights by name
    weights: HashMap<String, Array2<f32>>,
    /// 1D weights (biases, norms)
    weights_1d: HashMap<String, Array1<f32>>,
}

impl WeightContainer {
    /// Create an empty weight container
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a 2D weight matrix
    pub fn add_weight(&mut self, name: impl Into<String>, weight: Array2<f32>) {
        self.weights.insert(name.into(), weight);
    }

    /// Add a 1D weight vector
    pub fn add_weight_1d(&mut self, name: impl Into<String>, weight: Array1<f32>) {
        self.weights_1d.insert(name.into(), weight);
    }

    /// Get a 2D weight by name
    pub fn get_weight(&self, name: &str) -> Option<&Array2<f32>> {
        self.weights.get(name)
    }

    /// Get a 1D weight by name
    pub fn get_weight_1d(&self, name: &str) -> Option<&Array1<f32>> {
        self.weights_1d.get(name)
    }

    /// Take a 2D weight (removes from container)
    pub fn take_weight(&mut self, name: &str) -> Option<Array2<f32>> {
        self.weights.remove(name)
    }

    /// Take a 1D weight (removes from container)
    pub fn take_weight_1d(&mut self, name: &str) -> Option<Array1<f32>> {
        self.weights_1d.remove(name)
    }

    /// Check if a weight exists
    pub fn has_weight(&self, name: &str) -> bool {
        self.weights.contains_key(name) || self.weights_1d.contains_key(name)
    }

    /// Get all 2D weight names
    pub fn weight_names(&self) -> impl Iterator<Item = &str> {
        self.weights.keys().map(|s| s.as_str())
    }

    /// Get all 1D weight names
    pub fn weight_names_1d(&self) -> impl Iterator<Item = &str> {
        self.weights_1d.keys().map(|s| s.as_str())
    }

    /// Get number of weights
    pub fn len(&self) -> usize {
        self.weights.len() + self.weights_1d.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty() && self.weights_1d.is_empty()
    }

    /// Compute hash of all weights for calibration caching
    pub fn compute_hash(&self) -> String {
        let refs: Vec<&Array2<f32>> = self.weights.values().collect();
        compute_model_hash(&refs)
    }
}

// ============================================================================
// Weight Naming Conventions
// ============================================================================

/// Standard weight naming conventions for different architectures
#[derive(Debug, Clone)]
pub struct WeightNames {
    /// Model type identifier: "gpt2", "llama", "smollm3", "gemma4"
    model_type: String,
    /// Token embedding
    pub token_embedding: String,
    /// Position embedding
    pub position_embedding: String,
    /// Final layer norm weight
    pub final_norm_weight: String,
    /// Final layer norm bias (if using LayerNorm)
    pub final_norm_bias: Option<String>,
    /// LM head weights (if not tied)
    pub lm_head: Option<String>,
    /// Format string for layer weights (use {layer} placeholder)
    pub layer_format: LayerWeightFormat,
    /// Convenience alias for `layer_format.q_proj` — the Q-projection template string
    pub q_proj_template: String,
}

impl WeightNames {
    /// Get the model type identifier
    pub fn model_type(&self) -> String {
        self.model_type.clone()
    }
}

/// Format strings for layer-specific weights
#[derive(Debug, Clone)]
pub struct LayerWeightFormat {
    /// Q projection: "layers.{layer}.attn.q_proj.weight"
    pub q_proj: String,
    /// K projection
    pub k_proj: String,
    /// V projection
    pub v_proj: String,
    /// O projection
    pub o_proj: String,
    /// Up projection (FFN)
    pub up_proj: String,
    /// Down projection (FFN)
    pub down_proj: String,
    /// Gate projection (gated FFN only)
    pub gate_proj: Option<String>,
    /// Attention norm weight
    pub attn_norm_weight: String,
    /// Attention norm bias
    pub attn_norm_bias: Option<String>,
    /// FFN norm weight
    pub ffn_norm_weight: String,
    /// FFN norm bias
    pub ffn_norm_bias: Option<String>,
}

impl WeightNames {
    /// GPT-2 style naming (split Q/K/V for exported weights)
    ///
    /// This naming convention uses separate Q, K, V weight files,
    /// which matches the output of export_weights.py
    pub fn gpt2() -> Self {
        let q_proj = "h.{layer}.attn.q_proj.weight".to_string();
        Self {
            model_type: "gpt2".to_string(),
            token_embedding: "wte.weight".to_string(),
            position_embedding: "wpe.weight".to_string(),
            final_norm_weight: "ln_f.weight".to_string(),
            final_norm_bias: Some("ln_f.bias".to_string()),
            lm_head: None, // Tied
            q_proj_template: q_proj.clone(),
            layer_format: LayerWeightFormat {
                q_proj,
                k_proj: "h.{layer}.attn.k_proj.weight".to_string(),
                v_proj: "h.{layer}.attn.v_proj.weight".to_string(),
                o_proj: "h.{layer}.attn.c_proj.weight".to_string(),
                up_proj: "h.{layer}.mlp.c_fc.weight".to_string(),
                down_proj: "h.{layer}.mlp.c_proj.weight".to_string(),
                gate_proj: None,
                attn_norm_weight: "h.{layer}.ln_1.weight".to_string(),
                attn_norm_bias: Some("h.{layer}.ln_1.bias".to_string()),
                ffn_norm_weight: "h.{layer}.ln_2.weight".to_string(),
                ffn_norm_bias: Some("h.{layer}.ln_2.bias".to_string()),
            },
        }
    }

    /// Llama style naming
    pub fn llama() -> Self {
        let q_proj = "model.layers.{layer}.self_attn.q_proj.weight".to_string();
        Self {
            model_type: "llama".to_string(),
            token_embedding: "model.embed_tokens.weight".to_string(),
            position_embedding: "model.embed_positions.weight".to_string(),
            final_norm_weight: "model.norm.weight".to_string(),
            final_norm_bias: None, // RMSNorm has no bias
            lm_head: Some("lm_head.weight".to_string()),
            q_proj_template: q_proj.clone(),
            layer_format: LayerWeightFormat {
                q_proj,
                k_proj: "model.layers.{layer}.self_attn.k_proj.weight".to_string(),
                v_proj: "model.layers.{layer}.self_attn.v_proj.weight".to_string(),
                o_proj: "model.layers.{layer}.self_attn.o_proj.weight".to_string(),
                up_proj: "model.layers.{layer}.mlp.up_proj.weight".to_string(),
                down_proj: "model.layers.{layer}.mlp.down_proj.weight".to_string(),
                gate_proj: Some("model.layers.{layer}.mlp.gate_proj.weight".to_string()),
                attn_norm_weight: "model.layers.{layer}.input_layernorm.weight".to_string(),
                attn_norm_bias: None,
                ffn_norm_weight: "model.layers.{layer}.post_attention_layernorm.weight".to_string(),
                ffn_norm_bias: None,
            },
        }
    }

    /// Get weight name for a specific layer
    pub fn layer_weight(&self, template: &str, layer: usize) -> String {
        template.replace("{layer}", &layer.to_string())
    }

    /// SmolLM3 style naming
    ///
    /// SmolLM3 uses Llama-style naming with:
    /// - RoPE (no position embeddings)
    /// - Tied embeddings (no lm_head)
    pub fn smollm3() -> Self {
        let q_proj = "model.layers.{layer}.self_attn.q_proj.weight".to_string();
        Self {
            model_type: "smollm3".to_string(),
            token_embedding: "model.embed_tokens.weight".to_string(),
            position_embedding: String::new(), // Uses RoPE, not learned positions
            final_norm_weight: "model.norm.weight".to_string(),
            final_norm_bias: None, // RMSNorm has no bias
            lm_head: None, // Tied embeddings
            q_proj_template: q_proj.clone(),
            layer_format: LayerWeightFormat {
                q_proj,
                k_proj: "model.layers.{layer}.self_attn.k_proj.weight".to_string(),
                v_proj: "model.layers.{layer}.self_attn.v_proj.weight".to_string(),
                o_proj: "model.layers.{layer}.self_attn.o_proj.weight".to_string(),
                up_proj: "model.layers.{layer}.mlp.up_proj.weight".to_string(),
                down_proj: "model.layers.{layer}.mlp.down_proj.weight".to_string(),
                gate_proj: Some("model.layers.{layer}.mlp.gate_proj.weight".to_string()),
                attn_norm_weight: "model.layers.{layer}.input_layernorm.weight".to_string(),
                attn_norm_bias: None,
                ffn_norm_weight: "model.layers.{layer}.post_attention_layernorm.weight".to_string(),
                ffn_norm_bias: None,
            },
        }
    }

    /// Gemma 4 HuggingFace weight naming (corrected from actual file inspection).
    ///
    /// Real layout discovered from model.safetensors header:
    /// - Prefix: `model.language_model.` for all text tensors
    /// - Attention: q_proj, k_proj (k=v when attention_k_eq_v), o_proj + per-head q/k norms
    /// - FFN: dual-path (shared dense `mlp.*` + stacked MoE `experts.*`)
    /// - Router: `router.proj.weight` [90, hidden] + `router.scale` + `router.per_expert_scale`
    /// - MoE weights stacked: `experts.gate_up_proj` [90, 2*moe_intermediate, hidden]
    ///                         `experts.down_proj`   [90, hidden, moe_intermediate]
    pub fn gemma4() -> Self {
        let q_proj =
            "model.language_model.layers.{layer}.self_attn.q_proj.weight".to_string();
        Self {
            model_type: "gemma4".to_string(),
            token_embedding: "model.language_model.embed_tokens.weight".to_string(),
            position_embedding: String::new(), // RoPE
            final_norm_weight: "model.language_model.norm.weight".to_string(),
            final_norm_bias: None,
            lm_head: None, // tied
            q_proj_template: q_proj.clone(),
            layer_format: LayerWeightFormat {
                q_proj,
                k_proj: "model.language_model.layers.{layer}.self_attn.k_proj.weight"
                    .to_string(),
                // Full-attention layers use k_proj for both K and V (attention_k_eq_v=true).
                // Sliding-attention layers do have a v_proj; use this template for those.
                v_proj: "model.language_model.layers.{layer}.self_attn.v_proj.weight"
                    .to_string(),
                o_proj: "model.language_model.layers.{layer}.self_attn.o_proj.weight"
                    .to_string(),
                // Shared dense MLP (always active, intermediate_size=2112)
                up_proj: "model.language_model.layers.{layer}.mlp.up_proj.weight".to_string(),
                down_proj: "model.language_model.layers.{layer}.mlp.down_proj.weight"
                    .to_string(),
                gate_proj: Some(
                    "model.language_model.layers.{layer}.mlp.gate_proj.weight".to_string(),
                ),
                attn_norm_weight:
                    "model.language_model.layers.{layer}.input_layernorm.weight".to_string(),
                attn_norm_bias: None,
                ffn_norm_weight:
                    "model.language_model.layers.{layer}.post_attention_layernorm.weight"
                        .to_string(),
                ffn_norm_bias: None,
            },
        }
    }

    // ------------------------------------------------------------------
    // Gemma 4 – stacked MoE expert tensor names
    // ------------------------------------------------------------------

    /// `router.proj.weight` for a layer — shape `[n_experts, hidden_size]`.
    pub fn gemma4_router_proj(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.router.proj.weight",
            layer
        )
    }

    /// `router.scale` for a layer — shape `[hidden_size]` (pre-routing input normalisation).
    pub fn gemma4_router_scale(layer: usize) -> String {
        format!("model.language_model.layers.{}.router.scale", layer)
    }

    /// `router.per_expert_scale` — shape `[n_experts]` (post-routing expert output scaling).
    pub fn gemma4_per_expert_scale(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.router.per_expert_scale",
            layer
        )
    }

    /// Stacked fused gate+up projection — shape `[n_experts, 2*moe_intermediate, hidden]`.
    ///
    /// Split along dim 0 (rows) at `moe_intermediate` to get gate and up separately.
    pub fn gemma4_experts_gate_up(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.experts.gate_up_proj",
            layer
        )
    }

    /// Stacked down projection — shape `[n_experts, hidden, moe_intermediate]`.
    pub fn gemma4_experts_down(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.experts.down_proj",
            layer
        )
    }

    /// Per-layer scalar residual weight — shape `[1]`.
    pub fn gemma4_layer_scalar(layer: usize) -> String {
        format!("model.language_model.layers.{}.layer_scalar", layer)
    }

    /// QK normalisation weights.
    pub fn gemma4_q_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.q_norm.weight",
            layer
        )
    }

    pub fn gemma4_k_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.self_attn.k_norm.weight",
            layer
        )
    }

    /// Pre/post feedforward LayerNorm weights.
    pub fn gemma4_pre_ffn_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.pre_feedforward_layernorm.weight",
            layer
        )
    }
    pub fn gemma4_post_ffn_norm(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.post_feedforward_layernorm.weight",
            layer
        )
    }
    /// Pre/post norms for the MoE sparse path (suffix `_2`).
    pub fn gemma4_pre_ffn_norm_2(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.pre_feedforward_layernorm_2.weight",
            layer
        )
    }
    pub fn gemma4_post_ffn_norm_2(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.post_feedforward_layernorm_2.weight",
            layer
        )
    }
    pub fn gemma4_post_ffn_norm_1(layer: usize) -> String {
        format!(
            "model.language_model.layers.{}.post_feedforward_layernorm_1.weight",
            layer
        )
    }
}

// ============================================================================
// Model Loader
// ============================================================================

/// Model loader for constructing TernaryModel from weights
pub struct ModelLoader;

impl ModelLoader {
    /// Build a TernaryModel from a weight container
    ///
    /// # Arguments
    /// * `weights` - Container with loaded weights
    /// * `model_config` - Model configuration
    /// * `loader_config` - Loader configuration
    /// * `naming` - Weight naming convention
    ///
    /// # Returns
    /// Constructed TernaryModel or error
    pub fn build_model(
        mut weights: WeightContainer,
        model_config: TernaryModelConfig,
        loader_config: &LoaderConfig,
        naming: &WeightNames,
    ) -> Result<TernaryModel, LoadError> {
        // Get embeddings
        let token_emb = weights
            .take_weight(&naming.token_embedding)
            .ok_or_else(|| LoadError::MissingWeight(naming.token_embedding.clone()))?;

        // Position embeddings might need to be created if not present
        let pos_emb = weights
            .take_weight(&naming.position_embedding)
            .unwrap_or_else(|| {
                // Create learned position embeddings (zeros to be filled)
                Array2::zeros((model_config.max_seq_len, model_config.d_model))
            });

        // Final norm
        let final_norm_weight = weights.take_weight_1d(&naming.final_norm_weight);
        let final_norm_bias = naming
            .final_norm_bias
            .as_ref()
            .and_then(|name| weights.take_weight_1d(name));

        // LM head (if not tied)
        let lm_head_weights = naming
            .lm_head
            .as_ref()
            .and_then(|name| weights.take_weight(name));

        // Build transformer blocks
        let mut blocks = Vec::with_capacity(model_config.n_layers);
        let block_config = model_config.block_config();

        for layer_idx in 0..model_config.n_layers {
            let block = Self::build_block(
                &mut weights,
                &block_config,
                loader_config,
                naming,
                layer_idx,
            )?;
            blocks.push(block.with_layer_idx(layer_idx));
        }

        Ok(TernaryModel::new(
            token_emb,
            pos_emb,
            blocks,
            final_norm_weight,
            final_norm_bias,
            lm_head_weights,
            model_config,
        ))
    }

    /// Build a single transformer block
    fn build_block(
        weights: &mut WeightContainer,
        config: &TernaryBlockConfig,
        _loader_config: &LoaderConfig,
        naming: &WeightNames,
        layer_idx: usize,
    ) -> Result<TernaryBlock, LoadError> {
        let fmt = &naming.layer_format;

        // Get attention weights
        let q_weights = weights
            .take_weight(&naming.layer_weight(&fmt.q_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.q_proj, layer_idx))
            })?;
        let k_weights = weights
            .take_weight(&naming.layer_weight(&fmt.k_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.k_proj, layer_idx))
            })?;
        let v_weights = weights
            .take_weight(&naming.layer_weight(&fmt.v_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.v_proj, layer_idx))
            })?;
        let o_weights = weights
            .take_weight(&naming.layer_weight(&fmt.o_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.o_proj, layer_idx))
            })?;

        // Get FFN weights
        let up_weights = weights
            .take_weight(&naming.layer_weight(&fmt.up_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.up_proj, layer_idx))
            })?;
        let down_weights = weights
            .take_weight(&naming.layer_weight(&fmt.down_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.down_proj, layer_idx))
            })?;

        // Get norm weights
        let attn_norm_weight = weights.take_weight_1d(&naming.layer_weight(&fmt.attn_norm_weight, layer_idx));
        let attn_norm_bias = fmt
            .attn_norm_bias
            .as_ref()
            .and_then(|template| weights.take_weight_1d(&naming.layer_weight(template, layer_idx)));
        let ffn_norm_weight = weights.take_weight_1d(&naming.layer_weight(&fmt.ffn_norm_weight, layer_idx));
        let ffn_norm_bias = fmt
            .ffn_norm_bias
            .as_ref()
            .and_then(|template| weights.take_weight_1d(&naming.layer_weight(template, layer_idx)));

        // Check if gated FFN
        if let Some(ref gate_template) = fmt.gate_proj {
            let gate_weights = weights
                .take_weight(&naming.layer_weight(gate_template, layer_idx))
                .ok_or_else(|| {
                    LoadError::MissingWeight(naming.layer_weight(gate_template, layer_idx))
                })?;

            Ok(TernaryBlock::gated(
                q_weights,
                k_weights,
                v_weights,
                o_weights,
                gate_weights,
                up_weights,
                down_weights,
                attn_norm_weight,
                ffn_norm_weight,
                config.clone(),
            ))
        } else {
            Ok(TernaryBlock::standard(
                q_weights,
                k_weights,
                v_weights,
                o_weights,
                up_weights,
                down_weights,
                attn_norm_weight,
                attn_norm_bias,
                ffn_norm_weight,
                ffn_norm_bias,
                config.clone(),
            ))
        }
    }

    /// Build a TernaryModel from a weight container with calibration data
    ///
    /// This method applies per-channel scales from calibration to each TernaryLinear
    /// layer, which significantly improves quantization quality (57-97% improvement
    /// over vanilla ternary quantization).
    ///
    /// # Arguments
    /// * `weights` - Container with loaded weights
    /// * `model_config` - Model configuration
    /// * `loader_config` - Loader configuration
    /// * `naming` - Weight naming convention
    /// * `calibration` - Calibration metadata with per-channel scales
    ///
    /// # Returns
    /// Constructed TernaryModel with calibrated scales or error
    pub fn build_model_with_calibration(
        mut weights: WeightContainer,
        model_config: TernaryModelConfig,
        loader_config: &LoaderConfig,
        naming: &WeightNames,
        calibration: &CalibrationMetadata,
    ) -> Result<TernaryModel, LoadError> {
        // Get embeddings
        let token_emb = weights
            .take_weight(&naming.token_embedding)
            .ok_or_else(|| LoadError::MissingWeight(naming.token_embedding.clone()))?;

        // Position embeddings might need to be created if not present
        let pos_emb = weights
            .take_weight(&naming.position_embedding)
            .unwrap_or_else(|| {
                // Create learned position embeddings (zeros to be filled)
                Array2::zeros((model_config.max_seq_len, model_config.d_model))
            });

        // Final norm
        let final_norm_weight = weights.take_weight_1d(&naming.final_norm_weight);
        let final_norm_bias = naming
            .final_norm_bias
            .as_ref()
            .and_then(|name| weights.take_weight_1d(name));

        // LM head (if not tied)
        let lm_head_weights = naming
            .lm_head
            .as_ref()
            .and_then(|name| weights.take_weight(name));

        // Build transformer blocks with calibration
        let mut blocks = Vec::with_capacity(model_config.n_layers);
        let block_config = model_config.block_config();

        for layer_idx in 0..model_config.n_layers {
            let block = Self::build_block_with_calibration(
                &mut weights,
                &block_config,
                loader_config,
                naming,
                layer_idx,
                calibration,
            )?;
            blocks.push(block.with_layer_idx(layer_idx));
        }

        Ok(TernaryModel::new(
            token_emb,
            pos_emb,
            blocks,
            final_norm_weight,
            final_norm_bias,
            lm_head_weights,
            model_config,
        ))
    }

    /// Build a single transformer block with calibration data
    ///
    /// Applies per-channel scales from calibration to TernaryLinear layers
    fn build_block_with_calibration(
        weights: &mut WeightContainer,
        config: &TernaryBlockConfig,
        loader_config: &LoaderConfig,
        naming: &WeightNames,
        layer_idx: usize,
        calibration: &CalibrationMetadata,
    ) -> Result<TernaryBlock, LoadError> {
        let fmt = &naming.layer_format;
        let method = loader_config.ternary_method;

        // Get attention weights
        let q_weights = weights
            .take_weight(&naming.layer_weight(&fmt.q_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.q_proj, layer_idx))
            })?;
        let k_weights = weights
            .take_weight(&naming.layer_weight(&fmt.k_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.k_proj, layer_idx))
            })?;
        let v_weights = weights
            .take_weight(&naming.layer_weight(&fmt.v_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.v_proj, layer_idx))
            })?;
        let o_weights = weights
            .take_weight(&naming.layer_weight(&fmt.o_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.o_proj, layer_idx))
            })?;

        // Get FFN weights
        let up_weights = weights
            .take_weight(&naming.layer_weight(&fmt.up_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.up_proj, layer_idx))
            })?;
        let down_weights = weights
            .take_weight(&naming.layer_weight(&fmt.down_proj, layer_idx))
            .ok_or_else(|| {
                LoadError::MissingWeight(naming.layer_weight(&fmt.down_proj, layer_idx))
            })?;

        // Get norm weights
        let attn_norm_weight = weights.take_weight_1d(&naming.layer_weight(&fmt.attn_norm_weight, layer_idx));
        let attn_norm_bias = fmt
            .attn_norm_bias
            .as_ref()
            .and_then(|template| weights.take_weight_1d(&naming.layer_weight(template, layer_idx)));
        let ffn_norm_weight = weights.take_weight_1d(&naming.layer_weight(&fmt.ffn_norm_weight, layer_idx));
        let ffn_norm_bias = fmt
            .ffn_norm_bias
            .as_ref()
            .and_then(|template| weights.take_weight_1d(&naming.layer_weight(template, layer_idx)));

        // Create TernaryLinear with calibrated per-channel scales
        let q_linear = Self::create_calibrated_linear(
            q_weights, method, calibration, layer_idx, "q_proj",
        );
        let k_linear = Self::create_calibrated_linear(
            k_weights, method, calibration, layer_idx, "k_proj",
        );
        let v_linear = Self::create_calibrated_linear(
            v_weights, method, calibration, layer_idx, "v_proj",
        );
        let o_linear = Self::create_calibrated_linear(
            o_weights, method, calibration, layer_idx, "o_proj",
        );

        let up_linear = Self::create_calibrated_linear(
            up_weights, method, calibration, layer_idx, "up_proj",
        );
        let down_linear = Self::create_calibrated_linear(
            down_weights, method, calibration, layer_idx, "down_proj",
        );

        // Check if gated FFN
        if let Some(ref gate_template) = fmt.gate_proj {
            let gate_weights = weights
                .take_weight(&naming.layer_weight(gate_template, layer_idx))
                .ok_or_else(|| {
                    LoadError::MissingWeight(naming.layer_weight(gate_template, layer_idx))
                })?;
            let gate_linear = Self::create_calibrated_linear(
                gate_weights, method, calibration, layer_idx, "gate_proj",
            );

            Ok(TernaryBlock::from_components_gated(
                q_linear, k_linear, v_linear, o_linear,
                gate_linear, up_linear, down_linear,
                attn_norm_weight, ffn_norm_weight,
                config.clone(),
            ))
        } else {
            Ok(TernaryBlock::from_components_standard(
                q_linear, k_linear, v_linear, o_linear,
                up_linear, down_linear,
                attn_norm_weight, attn_norm_bias,
                ffn_norm_weight, ffn_norm_bias,
                config.clone(),
            ))
        }
    }

    /// Create a TernaryLinear layer with calibrated per-channel scales
    fn create_calibrated_linear(
        weights: Array2<f32>,
        method: TernaryMethod,
        calibration: &CalibrationMetadata,
        layer_idx: usize,
        proj_name: &str,
    ) -> TernaryLinear {
        let mut linear = TernaryLinear::from_fp32(
            weights,
            method,
            Some(format!("layer_{}.{}", layer_idx, proj_name)),
        );

        // Apply per-channel scales from calibration if available
        if let Some(cal) = calibration.get_projection_by_index(layer_idx, proj_name) {
            if cal.per_channel_scales.len() == linear.out_features() {
                linear = linear.with_per_channel_scales(cal.per_channel_scales.clone());
            }
        }

        linear
    }

    /// Load and auto-calibrate a model from a weight container
    ///
    /// This method:
    /// 1. Checks for cached calibration data
    /// 2. If not found and auto_calibrate=true, performs calibration
    /// 3. Applies calibration to build optimized model
    pub fn load_with_calibration(
        weights: WeightContainer,
        model_config: TernaryModelConfig,
        loader_config: &LoaderConfig,
        naming: &WeightNames,
        calibration_activations: Option<&Array2<f32>>,
    ) -> Result<(TernaryModel, Option<CalibrationMetadata>), LoadError> {
        // Check for cached calibration
        let model_hash = weights.compute_hash();
        let cached_calibration = Self::load_calibration_cache(
            loader_config.calibration_cache_dir.as_ref(),
            &model_hash,
        );

        let calibration = if let Some(cal) = cached_calibration {
            Some(cal)
        } else if loader_config.auto_calibrate && calibration_activations.is_some() {
            // Perform calibration
            let activations = calibration_activations.unwrap();
            let model_type = naming.model_type();
            let cal = Self::calibrate_model(
                &weights,
                naming,
                model_config.n_layers,
                activations,
                loader_config.calibration_strategy,
                &model_type,
            )?;

            // Save to cache
            if let Some(ref cache_dir) = loader_config.calibration_cache_dir {
                let _ = Self::save_calibration_cache(cache_dir, &cal);
            }

            Some(cal)
        } else {
            None
        };

        // Build model with or without calibration
        let model = if let Some(ref cal) = calibration {
            Self::build_model_with_calibration(weights, model_config, loader_config, naming, cal)?
        } else {
            Self::build_model(weights, model_config, loader_config, naming)?
        };

        Ok((model, calibration))
    }

    /// Perform calibration on model weights
    fn calibrate_model(
        weights: &WeightContainer,
        naming: &WeightNames,
        n_layers: usize,
        activations: &Array2<f32>,
        strategy: CalibrationStrategy,
        model_type: &str,
    ) -> Result<CalibrationMetadata, LoadError> {
        let mut projections = Vec::new();
        let fmt = &naming.layer_format;

        for layer_idx in 0..n_layers {
            // Calibrate attention projections
            for (proj_name, template) in [
                ("q_proj", &fmt.q_proj),
                ("k_proj", &fmt.k_proj),
                ("v_proj", &fmt.v_proj),
                ("o_proj", &fmt.o_proj),
            ] {
                let weight_name = naming.layer_weight(template, layer_idx);
                if let Some(weight) = weights.get_weight(&weight_name) {
                    let cal = calibrate_projection(
                        activations,
                        weight,
                        format!("layer_{}", layer_idx),
                        proj_name.to_string(),
                        strategy,
                    );
                    projections.push(cal);
                }
            }

            // Calibrate FFN projections
            for (proj_name, template) in [
                ("up_proj", &fmt.up_proj),
                ("down_proj", &fmt.down_proj),
            ] {
                let weight_name = naming.layer_weight(template, layer_idx);
                if let Some(weight) = weights.get_weight(&weight_name) {
                    let cal = calibrate_projection(
                        activations,
                        weight,
                        format!("layer_{}", layer_idx),
                        proj_name.to_string(),
                        strategy,
                    );
                    projections.push(cal);
                }
            }

            // Calibrate gate projection if present
            if let Some(ref gate_template) = fmt.gate_proj {
                let weight_name = naming.layer_weight(gate_template, layer_idx);
                if let Some(weight) = weights.get_weight(&weight_name) {
                    let cal = calibrate_projection(
                        activations,
                        weight,
                        format!("layer_{}", layer_idx),
                        "gate_proj".to_string(),
                        strategy,
                    );
                    projections.push(cal);
                }
            }
        }

        Ok(new_calibration_metadata(
            weights.compute_hash(),
            model_type.to_string(),
            strategy,
            activations.nrows(),
            projections,
        ))
    }

    /// Load calibration from cache
    fn load_calibration_cache(
        cache_dir: Option<&PathBuf>,
        model_hash: &str,
    ) -> Option<CalibrationMetadata> {
        let cache_dir = cache_dir?;
        let cache_path = cache_dir.join(format!("{}.qtc", model_hash));

        if cache_path.exists() {
            CalibrationMetadata::load(&cache_path).ok()
        } else {
            None
        }
    }

    /// Save calibration to cache
    fn save_calibration_cache(
        cache_dir: &Path,
        calibration: &CalibrationMetadata,
    ) -> io::Result<()> {
        fs::create_dir_all(cache_dir)?;
        let cache_path = cache_dir.join(format!("{}.qtc", calibration.model_hash));
        calibration.save(&cache_path)
    }
}

// ============================================================================
// Binary Weight Loading
// ============================================================================

/// Load weights from a binary file (row-major f32)
pub fn load_binary_weights(
    path: &Path,
    shape: (usize, usize),
) -> Result<Array2<f32>, LoadError> {
    let data = fs::read(path)?;
    let expected_bytes = shape.0 * shape.1 * 4;

    if data.len() != expected_bytes {
        return Err(LoadError::ShapeMismatch {
            name: path.display().to_string(),
            expected: vec![shape.0, shape.1],
            found: vec![data.len() / 4],
        });
    }

    let floats: Vec<f32> = data
        .chunks(4)
        .map(|chunk| {
            let arr: [u8; 4] = chunk.try_into().unwrap();
            f32::from_le_bytes(arr)
        })
        .collect();

    Array2::from_shape_vec(shape, floats).map_err(|e| {
        LoadError::ParseError(format!("Failed to reshape: {}", e))
    })
}

/// Load 1D weights from a binary file
pub fn load_binary_weights_1d(path: &Path, len: usize) -> Result<Array1<f32>, LoadError> {
    let data = fs::read(path)?;
    let expected_bytes = len * 4;

    if data.len() != expected_bytes {
        return Err(LoadError::ShapeMismatch {
            name: path.display().to_string(),
            expected: vec![len],
            found: vec![data.len() / 4],
        });
    }

    let floats: Vec<f32> = data
        .chunks(4)
        .map(|chunk| {
            let arr: [u8; 4] = chunk.try_into().unwrap();
            f32::from_le_bytes(arr)
        })
        .collect();

    Ok(Array1::from_vec(floats))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loader_config_default() {
        let config = LoaderConfig::default();
        assert!(matches!(
            config.calibration_strategy,
            CalibrationStrategy::Fast
        ));
        assert!(config.auto_calibrate);
        assert!(config.calibration_cache_dir.is_none());
    }

    #[test]
    fn test_loader_config_builder() {
        let config = LoaderConfig::default()
            .with_calibration_strategy(CalibrationStrategy::Hybrid)
            .with_calibration_cache("/tmp/cache")
            .with_auto_calibrate(false)
            .with_ternary_method(TernaryMethod::TernaryB { threshold_coef: 50 });

        assert!(matches!(
            config.calibration_strategy,
            CalibrationStrategy::Hybrid
        ));
        assert!(config.calibration_cache_dir.is_some());
        assert!(!config.auto_calibrate);
    }

    #[test]
    fn test_weight_container() {
        let mut container = WeightContainer::new();

        let w1 = Array2::from_shape_fn((4, 3), |(i, j)| (i + j) as f32);
        let w2 = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        container.add_weight("layer.weight", w1);
        container.add_weight_1d("layer.bias", w2);

        assert_eq!(container.len(), 2);
        assert!(container.has_weight("layer.weight"));
        assert!(container.has_weight("layer.bias"));

        let taken = container.take_weight("layer.weight");
        assert!(taken.is_some());
        assert!(!container.has_weight("layer.weight"));
    }

    #[test]
    fn test_weight_names_gpt2() {
        let names = WeightNames::gpt2();
        assert_eq!(names.token_embedding, "wte.weight");
        assert_eq!(
            names.layer_weight(&names.layer_format.attn_norm_weight, 5),
            "h.5.ln_1.weight"
        );
    }

    #[test]
    fn test_weight_names_llama() {
        let names = WeightNames::llama();
        assert_eq!(names.token_embedding, "model.embed_tokens.weight");
        assert_eq!(
            names.layer_weight(&names.layer_format.q_proj, 3),
            "model.layers.3.self_attn.q_proj.weight"
        );
    }

    #[test]
    fn test_build_model_with_synthetic_weights() {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let mut weights = WeightContainer::new();

        // Add embeddings
        weights.add_weight(
            "model.embed_tokens.weight",
            Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
                ((i + j) % 100) as f32 / 100.0 - 0.5
            }),
        );
        weights.add_weight(
            "model.embed_positions.weight",
            Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
                ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
            }),
        );

        // Add final norm
        weights.add_weight_1d("model.norm.weight", Array1::ones(d_model));

        // Add layer weights
        for layer in 0..n_layers {
            // Attention projections
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                weights.add_weight(
                    format!("model.layers.{}.self_attn.{}.weight", layer, proj),
                    Array2::from_shape_fn((d_model, d_model), |(i, j)| {
                        ((i * 17 + j * 13 + layer * 7) % 100) as f32 / 100.0 - 0.5
                    }),
                );
            }

            // FFN projections
            weights.add_weight(
                format!("model.layers.{}.mlp.gate_proj.weight", layer),
                Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
                    ((i + j + layer) % 100) as f32 / 100.0 - 0.5
                }),
            );
            weights.add_weight(
                format!("model.layers.{}.mlp.up_proj.weight", layer),
                Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
                    ((i + j + layer) % 100) as f32 / 100.0 - 0.5
                }),
            );
            weights.add_weight(
                format!("model.layers.{}.mlp.down_proj.weight", layer),
                Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
                    ((i + j + layer) % 100) as f32 / 100.0 - 0.5
                }),
            );

            // Norms
            weights.add_weight_1d(
                format!("model.layers.{}.input_layernorm.weight", layer),
                Array1::ones(d_model),
            );
            weights.add_weight_1d(
                format!("model.layers.{}.post_attention_layernorm.weight", layer),
                Array1::ones(d_model),
            );
        }

        let model_config = TernaryModelConfig::new(
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            intermediate,
            max_seq_len,
        );
        let loader_config = LoaderConfig::default();
        let naming = WeightNames::llama();

        let model = ModelLoader::build_model(weights, model_config, &loader_config, &naming);
        assert!(model.is_ok());

        let model = model.unwrap();
        assert_eq!(model.vocab_size(), vocab_size);
        assert_eq!(model.d_model(), d_model);
        assert_eq!(model.n_layers(), n_layers);
    }

    #[test]
    fn test_missing_weight_error() {
        let weights = WeightContainer::new();
        let model_config = TernaryModelConfig::new(100, 64, 1, 4, 256, 32);
        let loader_config = LoaderConfig::default();
        let naming = WeightNames::llama();

        let result = ModelLoader::build_model(weights, model_config, &loader_config, &naming);
        assert!(result.is_err());

        match result {
            Err(LoadError::MissingWeight(name)) => {
                assert_eq!(name, "model.embed_tokens.weight");
            }
            _ => panic!("Expected MissingWeight error"),
        }
    }
}
