//! BitNet B1.58 model loader and inference engine.
//!
//! Implements the architecture from Microsoft's `bitnet-b1.58-2B-4T`:
//!   - GQA with 20 Q-heads / 5 KV-heads, head_dim = 128
//!   - RoPE positional encoding (theta = 500_000)
//!   - Squared-ReLU gated FFN  (`relu²(gate) * up → sub_norm → down`)
//!   - Two extra sub-norm layers per block: `attn_sub_norm`, `ffn_sub_norm`
//!   - U8-packed ternary weights ({−1, 0, +1} × scalar scale), 4 values per byte
//!   - `tie_word_embeddings = true`
//!
//! # Weight format
//! Each projection weight tensor is stored as `dtype=U8` with shape
//! `[out_features/4, in_features]`.  A companion scalar tensor
//! `<name>_scale` stores the dequantization factor as a single BF16 value.
//!
//! # Usage (after download)
//! ```no_run
//! use std::path::Path;
//! use sds_quantization::bitnet::{BitNetConfig, BitNetLoader};
//!
//! let dir = Path::new("/path/to/bitnet-b1.58-2B-4T");
//! let cfg = BitNetConfig::from_file(&dir.join("config.json")).unwrap();
//! let mut loader = BitNetLoader::open(dir, &cfg).unwrap();
//! let block = loader.load_layer(0).unwrap();
//! ```

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::{Array1, Array2, Array4};
use serde_json::Value;

use crate::norms::RMSNorm;
use crate::rope::{RoPEConfig, RoPECache};
use crate::safetensors::{
    read_tensor_bytes_pub, bytes_to_f32_vec_pub, unpack_u8_ternary, TensorInfo,
    SafetensorsLoader,
};
use crate::weight_loader::LoadError;

// ============================================================================
// Config
// ============================================================================

/// Configuration for BitNet B1.58 (`config.json`).
#[derive(Debug, Clone)]
pub struct BitNetConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Head dimension = hidden_size / num_attention_heads
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    /// Always true for BitNet B1.58 — lm_head shares embed_tokens weights.
    pub tie_word_embeddings: bool,
}

impl BitNetConfig {
    /// Parse from a `config.json` JSON string.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| format!("JSON parse error: {}", e))?;

        let get_usize = |field: &str| -> Result<usize, String> {
            root.get(field)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing or non-integer field: {}", field))
        };

        let hidden_size = get_usize("hidden_size")?;
        let num_attention_heads = get_usize("num_attention_heads")?;
        let head_dim = hidden_size / num_attention_heads;

        Ok(Self {
            hidden_size,
            num_hidden_layers: get_usize("num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads: get_usize("num_key_value_heads")?,
            head_dim,
            intermediate_size: get_usize("intermediate_size")?,
            vocab_size: get_usize("vocab_size")?,
            rms_norm_eps: root
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .ok_or("missing rms_norm_eps")? as f32,
            rope_theta: root
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .unwrap_or(10_000.0) as f32,
            max_position_embeddings: root
                .get("max_position_embeddings")
                .and_then(|v| v.as_u64())
                .unwrap_or(8192) as usize,
            tie_word_embeddings: root
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        })
    }

    /// Load from a `config.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let json = fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
        Self::from_json(&json)
    }
}

// ============================================================================
// Layer weights (dequantized)
// ============================================================================

/// All weights for one BitNet B1.58 transformer layer, fully dequantized to f32.
pub struct BitNetLayerWeights {
    pub layer_idx: usize,

    // Attention (dequantized from U8 ternary)
    pub q_proj: Array2<f32>,
    pub k_proj: Array2<f32>,
    pub v_proj: Array2<f32>,
    pub o_proj: Array2<f32>,

    // Extra post-attention sub-norm (hidden_size)
    pub attn_sub_norm: Array1<f32>,

    // Norms
    pub input_layernorm: Array1<f32>,
    pub post_attention_layernorm: Array1<f32>,

    // FFN (dequantized from U8 ternary)
    pub gate_proj: Array2<f32>,
    pub up_proj: Array2<f32>,
    pub down_proj: Array2<f32>,

    // Extra intermediate sub-norm (intermediate_size)
    pub ffn_sub_norm: Array1<f32>,
}

// ============================================================================
// Seek-based loader
// ============================================================================

/// Seek-based loader for a single-file `model.safetensors` BitNet checkpoint.
///
/// The file handle is kept open; each `load_layer()` call seeks to the
/// relevant tensors without buffering the entire file.
pub struct BitNetLoader {
    file: fs::File,
    header: HashMap<String, TensorInfo>,
    data_start: u64,
    pub config: BitNetConfig,
    pub path: PathBuf,
}

impl BitNetLoader {
    /// Open a BitNet model directory.  Reads the header but not the tensors.
    pub fn open(dir: &Path, cfg: &BitNetConfig) -> Result<Self, LoadError> {
        let st_path = dir.join("model.safetensors");
        if !st_path.exists() {
            return Err(LoadError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("model.safetensors not found in {}", dir.display()),
            )));
        }

        let header_map = SafetensorsLoader::inspect(&st_path)?;

        // Compute data_start from the file
        let mut file = fs::File::open(&st_path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| LoadError::ParseError(format!("header len read: {}", e)))?;
        let header_len = u64::from_le_bytes(len_buf);
        let data_start = 8 + header_len;

        Ok(Self {
            file,
            header: header_map,
            data_start,
            config: cfg.clone(),
            path: st_path,
        })
    }

    /// Number of tensors in the safetensors file.
    pub fn n_tensors(&self) -> usize {
        self.header.len()
    }

    /// Load one transformer layer's weights (dequantized to f32).
    pub fn load_layer(&mut self, layer_idx: usize) -> Result<BitNetLayerWeights, LoadError> {
        let n = layer_idx;

        // Helper closures
        let load_ternary_2d = |file: &mut fs::File,
                               header: &HashMap<String, TensorInfo>,
                               data_start: u64,
                               name: &str,
                               scale_name: &str|
         -> Result<Array2<f32>, LoadError> {
            let info = header.get(name).ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;
            let scale_info = header
                .get(scale_name)
                .ok_or_else(|| LoadError::MissingWeight(scale_name.to_string()))?;

            let bytes = read_tensor_bytes_pub(file, info, data_start)?;
            let scale_bytes = read_tensor_bytes_pub(file, scale_info, data_start)?;
            let scale_vec = bytes_to_f32_vec_pub(&scale_bytes, scale_info.dtype, 1)?;
            let scale = scale_vec[0];

            let n_packed_rows = info.shape[0];
            let n_cols = info.shape[1];
            Ok(unpack_u8_ternary(&bytes, n_packed_rows, n_cols, scale))
        };

        let load_1d = |file: &mut fs::File,
                       header: &HashMap<String, TensorInfo>,
                       data_start: u64,
                       name: &str|
         -> Result<Array1<f32>, LoadError> {
            let info = header.get(name).ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;
            let bytes = read_tensor_bytes_pub(file, info, data_start)?;
            let floats = bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;
            Ok(Array1::from_vec(floats))
        };

        let f = &mut self.file;
        let h = &self.header;
        let ds = self.data_start;

        let q_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.self_attn.q_proj.weight"),
            &format!("model.layers.{n}.self_attn.q_proj.weight_scale"),
        )?;
        let k_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.self_attn.k_proj.weight"),
            &format!("model.layers.{n}.self_attn.k_proj.weight_scale"),
        )?;
        let v_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.self_attn.v_proj.weight"),
            &format!("model.layers.{n}.self_attn.v_proj.weight_scale"),
        )?;
        let o_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.self_attn.o_proj.weight"),
            &format!("model.layers.{n}.self_attn.o_proj.weight_scale"),
        )?;
        let gate_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.mlp.gate_proj.weight"),
            &format!("model.layers.{n}.mlp.gate_proj.weight_scale"),
        )?;
        let up_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.mlp.up_proj.weight"),
            &format!("model.layers.{n}.mlp.up_proj.weight_scale"),
        )?;
        let down_proj = load_ternary_2d(
            f, h, ds,
            &format!("model.layers.{n}.mlp.down_proj.weight"),
            &format!("model.layers.{n}.mlp.down_proj.weight_scale"),
        )?;

        let attn_sub_norm = load_1d(f, h, ds,
            &format!("model.layers.{n}.self_attn.attn_sub_norm.weight"))?;
        let input_layernorm = load_1d(f, h, ds,
            &format!("model.layers.{n}.input_layernorm.weight"))?;
        let post_attention_layernorm = load_1d(f, h, ds,
            &format!("model.layers.{n}.post_attention_layernorm.weight"))?;
        let ffn_sub_norm = load_1d(f, h, ds,
            &format!("model.layers.{n}.mlp.ffn_sub_norm.weight"))?;

        Ok(BitNetLayerWeights {
            layer_idx,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            attn_sub_norm,
            input_layernorm,
            post_attention_layernorm,
            gate_proj,
            up_proj,
            down_proj,
            ffn_sub_norm,
        })
    }

    /// Load the token embedding table `[vocab_size, hidden_size]`.
    pub fn load_embed_tokens(&mut self) -> Result<Array2<f32>, LoadError> {
        let info = self
            .header
            .get("model.embed_tokens.weight")
            .ok_or_else(|| LoadError::MissingWeight("model.embed_tokens.weight".into()))?
            .clone();
        let bytes = read_tensor_bytes_pub(&mut self.file, &info, self.data_start)?;
        let floats = bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;
        let rows = info.shape[0];
        let cols = info.shape[1];
        Array2::from_shape_vec((rows, cols), floats)
            .map_err(|e| LoadError::ParseError(format!("embed_tokens reshape: {}", e)))
    }

    /// Load the final RMSNorm weights `[hidden_size]`.
    pub fn load_final_norm(&mut self) -> Result<Array1<f32>, LoadError> {
        let info = self
            .header
            .get("model.norm.weight")
            .ok_or_else(|| LoadError::MissingWeight("model.norm.weight".into()))?
            .clone();
        let bytes = read_tensor_bytes_pub(&mut self.file, &info, self.data_start)?;
        let floats = bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;
        Ok(Array1::from_vec(floats))
    }
}

// ============================================================================
// BitNetBlock — single transformer layer
// ============================================================================

/// One BitNet B1.58 transformer layer (fully dequantized, FP32 forward pass).
///
/// # Architecture
/// ```text
/// # Attention sub-block
/// x_norm    = rms_norm(x, input_layernorm)
/// q, k, v   = proj(x_norm)                   # ternary matmuls
/// q, k      = rope(q, k, positions)
/// attn_out  = sdpa(q, k, v)                  # causal, FP32
/// attn_out  = o_proj(attn_out)
/// attn_out  = rms_norm(attn_out, attn_sub_norm)   # ← extra sub-norm
/// x         = x + attn_out
///
/// # FFN sub-block
/// x_norm2   = rms_norm(x, post_attention_layernorm)
/// gate      = gate_proj(x_norm2)
/// up        = up_proj(x_norm2)
/// inter     = relu²(gate) * up               # squared-ReLU gating
/// inter     = rms_norm(inter, ffn_sub_norm)  # ← extra sub-norm
/// x         = x + down_proj(inter)
/// ```
pub struct BitNetBlock {
    layer_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,

    // Attention
    q_proj: Array2<f32>,
    k_proj: Array2<f32>,
    v_proj: Array2<f32>,
    o_proj: Array2<f32>,
    attn_sub_norm: RMSNorm,

    // Norms
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,

    // FFN
    gate_proj: Array2<f32>,
    up_proj: Array2<f32>,
    down_proj: Array2<f32>,
    ffn_sub_norm: RMSNorm,

    // RoPE (shared across layers — the cos/sin table is identical for
    // every block, so building one per layer wastes memory)
    rope_cache: Arc<RoPECache>,
}

impl BitNetBlock {
    /// Construct from loaded weights and config, building a private RoPE cache.
    ///
    /// When constructing many blocks, prefer [`Self::from_weights_shared_rope`]
    /// with a single shared cache.
    pub fn from_weights(weights: BitNetLayerWeights, cfg: &BitNetConfig) -> Self {
        let rope_cache = Arc::new(RoPECache::new(&Self::rope_config(cfg)));
        Self::from_weights_shared_rope(weights, cfg, rope_cache)
    }

    /// RoPE configuration for a BitNet model config.
    pub fn rope_config(cfg: &BitNetConfig) -> RoPEConfig {
        RoPEConfig::new(cfg.rope_theta, cfg.head_dim, cfg.max_position_embeddings)
    }

    /// Construct from loaded weights and config, sharing a RoPE cache.
    pub fn from_weights_shared_rope(
        weights: BitNetLayerWeights,
        cfg: &BitNetConfig,
        rope_cache: Arc<RoPECache>,
    ) -> Self {
        let eps = cfg.rms_norm_eps;

        Self {
            layer_idx: weights.layer_idx,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            q_proj: weights.q_proj,
            k_proj: weights.k_proj,
            v_proj: weights.v_proj,
            o_proj: weights.o_proj,
            attn_sub_norm: RMSNorm::new(weights.attn_sub_norm, eps),
            input_layernorm: RMSNorm::new(weights.input_layernorm, eps),
            post_attention_layernorm: RMSNorm::new(weights.post_attention_layernorm, eps),
            gate_proj: weights.gate_proj,
            up_proj: weights.up_proj,
            down_proj: weights.down_proj,
            ffn_sub_norm: RMSNorm::new(weights.ffn_sub_norm, eps),
            rope_cache,
        }
    }

    /// Forward pass.  `positions` is the absolute token position for each row of `x`.
    ///
    /// # Arguments
    /// * `x`         - `[seq_len, hidden_size]`
    /// * `positions` - `[seq_len]` absolute positions (0-indexed)
    ///
    /// # Returns
    /// `[seq_len, hidden_size]`
    pub fn forward(&self, x: &Array2<f32>, positions: &[usize]) -> Array2<f32> {
        let x = x.clone();

        // 1. Attention sub-block  (attn_sub_norm is inside attention_forward, before o_proj)
        let x_norm = self.input_layernorm.forward(&x);
        let attn_out = self.attention_forward(&x_norm, positions);
        let x = x + attn_out;

        // 2. FFN sub-block
        let x_norm2 = self.post_attention_layernorm.forward(&x);
        let ffn_out = self.ffn_forward(&x_norm2);
        x + ffn_out
    }

    fn attention_forward(&self, x: &Array2<f32>, positions: &[usize]) -> Array2<f32> {
        let seq_len = x.nrows();

        // ActQuant before Q/K/V projections (same quantized input for all three)
        let x_q = act_quant(x);

        // Project Q, K, V
        let q = x_q.dot(&self.q_proj.t()); // [seq, n_heads * head_dim]
        let k = x_q.dot(&self.k_proj.t()); // [seq, n_kv_heads * head_dim]
        let v = x_q.dot(&self.v_proj.t()); // [seq, n_kv_heads * head_dim]

        // Reshape for RoPE: [1, n_heads, seq, head_dim]
        let q4 = reshape_to_4d(&q, 1, self.n_heads, seq_len, self.head_dim);
        let k4 = reshape_to_4d(&k, 1, self.n_kv_heads, seq_len, self.head_dim);

        // Apply RoPE
        let (q4r, k4r) = self.rope_cache.apply_qk(&q4, &k4, positions);

        // Back to [seq, n_heads * head_dim]
        let q = reshape_from_4d(&q4r, seq_len, self.n_heads * self.head_dim);
        let k = reshape_from_4d(&k4r, seq_len, self.n_kv_heads * self.head_dim);

        // Reshape for SDPA
        let q3 = reshape_3d(&q, seq_len, self.n_heads, self.head_dim);    // [seq, n_heads, head_dim]
        let k3 = reshape_3d(&k, seq_len, self.n_kv_heads, self.head_dim);
        let v3 = reshape_3d(&v, seq_len, self.n_kv_heads, self.head_dim);

        // Expand KV heads for GQA
        let kv_per_q = self.n_heads / self.n_kv_heads;
        let k3e = expand_kv_heads(&k3, kv_per_q);  // [seq, n_heads, head_dim]
        let v3e = expand_kv_heads(&v3, kv_per_q);

        // Causal scaled dot-product attention
        let attn_out = causal_sdpa(&q3, &k3e, &v3e, self.head_dim);  // [seq, n_heads, head_dim]

        // Flatten, apply attn_sub_norm, ActQuant, then output projection
        // (BitNet: sub_norm is applied BEFORE o_proj, unlike standard LLaMA)
        let attn_flat = flatten_heads(&attn_out, seq_len, self.n_heads * self.head_dim);
        let attn_normed = self.attn_sub_norm.forward(&attn_flat);
        // ActQuant before o_proj
        let attn_q = act_quant(&attn_normed);
        attn_q.dot(&self.o_proj.t())
    }

    fn ffn_forward(&self, x: &Array2<f32>) -> Array2<f32> {
        // ActQuant before gate and up projections (same quantized input for both)
        let x_q = act_quant(x);

        let gate = x_q.dot(&self.gate_proj.t()); // [seq, intermediate]
        let up = x_q.dot(&self.up_proj.t());      // [seq, intermediate]

        // Squared-ReLU gating: relu²(gate) * up
        let inter = gate.mapv(relu2) * &up;       // [seq, intermediate]

        // ffn_sub_norm is applied per-token across the intermediate dimension
        let inter = self.ffn_sub_norm.forward(&inter);

        // ActQuant before down projection
        let inter_q = act_quant(&inter);
        inter_q.dot(&self.down_proj.t())          // [seq, hidden]
    }

    /// Forward pass with KV cache.
    ///
    /// During prefill, processes all positions and populates `layer_cache`.
    /// During decode, processes one new token and appends to `layer_cache`.
    pub fn forward_cached(
        &self,
        x: &Array2<f32>,
        positions: &[usize],
        layer_cache: &mut LayerKVCache,
        is_prefill: bool,
    ) -> Array2<f32> {
        let x_norm = self.input_layernorm.forward(x);
        let attn_out = self.attention_forward_cached(&x_norm, positions, layer_cache, is_prefill);
        let x = x + attn_out;

        let x_norm2 = self.post_attention_layernorm.forward(&x);
        let ffn_out = self.ffn_forward(&x_norm2);
        x + ffn_out
    }

    /// Attention forward with KV cache.
    ///
    /// Prefill: compute Q/K/V for all positions, store K/V in cache, run
    /// standard causal SDPA.
    ///
    /// Decode: compute Q/K/V for one new token, append K/V to cache, run
    /// single-query attention against the full cache via `decode_sdpa`.
    fn attention_forward_cached(
        &self,
        x: &Array2<f32>,
        positions: &[usize],
        layer_cache: &mut LayerKVCache,
        is_prefill: bool,
    ) -> Array2<f32> {
        let seq_len = x.nrows();
        let x_q = act_quant(x);

        let q = x_q.dot(&self.q_proj.t());
        let k = x_q.dot(&self.k_proj.t());
        let v = x_q.dot(&self.v_proj.t());

        // Apply RoPE to Q and K
        let q4 = reshape_to_4d(&q, 1, self.n_heads, seq_len, self.head_dim);
        let k4 = reshape_to_4d(&k, 1, self.n_kv_heads, seq_len, self.head_dim);
        let (q4r, k4r) = self.rope_cache.apply_qk(&q4, &k4, positions);
        let q = reshape_from_4d(&q4r, seq_len, self.n_heads * self.head_dim);
        let k = reshape_from_4d(&k4r, seq_len, self.n_kv_heads * self.head_dim);

        // Reshape to 3D: [seq, heads, dim]
        let q3 = reshape_3d(&q, seq_len, self.n_heads, self.head_dim);
        let k3 = reshape_3d(&k, seq_len, self.n_kv_heads, self.head_dim);
        let v3 = reshape_3d(&v, seq_len, self.n_kv_heads, self.head_dim);

        let attn_flat = if is_prefill {
            // Populate cache with all positions (unexpanded, n_kv_heads resolution)
            for t in 0..seq_len {
                layer_cache.append(k3[t].clone(), v3[t].clone());
            }
            // Standard causal SDPA over the full sequence
            let k3e = expand_kv_heads(&k3, self.n_heads / self.n_kv_heads);
            let v3e = expand_kv_heads(&v3, self.n_heads / self.n_kv_heads);
            let attn_out = causal_sdpa(&q3, &k3e, &v3e, self.head_dim);
            flatten_heads(&attn_out, seq_len, self.n_heads * self.head_dim)
        } else {
            // Decode: single new token (seq_len == 1). Hard assert — with
            // seq_len > 1 the code below would silently drop tokens.
            assert_eq!(seq_len, 1, "decode path expects exactly one new token");
            // Append new K/V to cache
            layer_cache.append(k3[0].clone(), v3[0].clone());

            // Expand full cache for GQA
            let kv_per_q = self.n_heads / self.n_kv_heads;
            let cache_len = layer_cache.len();

            let mut out_flat = Array2::<f32>::zeros((1, self.n_heads * self.head_dim));
            for h in 0..self.n_heads {
                let kv_h = h / kv_per_q;
                // Build K and V slices for this head from the full cache
                let k_cache: Vec<Vec<f32>> = (0..cache_len)
                    .map(|t| layer_cache.k[t][kv_h].clone())
                    .collect();
                let v_cache: Vec<Vec<f32>> = (0..cache_len)
                    .map(|t| layer_cache.v[t][kv_h].clone())
                    .collect();
                let q_vec = q3[0][h].clone();
                let head_out = decode_sdpa(&q_vec, &k_cache, &v_cache, self.head_dim);
                for d in 0..self.head_dim {
                    out_flat[[0, h * self.head_dim + d]] = head_out[d];
                }
            }
            out_flat
        };

        let attn_normed = self.attn_sub_norm.forward(&attn_flat);
        let attn_q = act_quant(&attn_normed);
        attn_q.dot(&self.o_proj.t())
    }

    /// Layer index.
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }
}

// ============================================================================
// BitNetModel — full model with generation
// ============================================================================

/// Full BitNet B1.58 model — all layers cached in RAM after `load()`.
///
/// After loading, every transformer layer is held in RAM as dequantized f32
/// tensors (~9.6 GB for 30 layers of BitNet B1.58 2B).  Subsequent `forward()`
/// calls require no disk I/O and no per-call deserialization.
///
/// Memory requirement: ~9.6 GB for all 30 layers + ~1.3 GB embedding table
/// = ~10.9 GB total.  Ensure the process has sufficient address space before
/// calling `load()`.
pub struct BitNetModel {
    pub config: BitNetConfig,
    embed_tokens: Array2<f32>,  // [vocab_size, hidden_size]
    final_norm: RMSNorm,
    /// All transformer layers, dequantized and held in RAM.
    layers: Vec<BitNetBlock>,
    // lm_head = embed_tokens.T  (tied weights — no separate tensor)
}

impl BitNetModel {
    /// Load the model, caching all layers in RAM.
    ///
    /// Reads every transformer layer from disk and dequantizes the weights to
    /// f32.  After `load()` returns, no further disk I/O is needed.
    ///
    /// Peak RAM usage is approximately 10.9 GB for BitNet B1.58 2B (30 layers).
    pub fn load(dir: &Path) -> Result<Self, String> {
        let cfg = BitNetConfig::from_file(&dir.join("config.json"))?;
        let mut loader = BitNetLoader::open(dir, &cfg)
            .map_err(|e| format!("BitNetLoader::open: {}", e))?;

        println!("Loading embed_tokens...");
        let embed_tokens = loader
            .load_embed_tokens()
            .map_err(|e| format!("embed_tokens: {}", e))?;

        println!("Loading final norm...");
        let final_norm_w = loader
            .load_final_norm()
            .map_err(|e| format!("final norm: {}", e))?;
        let final_norm = RMSNorm::new(final_norm_w, cfg.rms_norm_eps);

        println!("Loading {} transformer layers...", cfg.num_hidden_layers);
        let rope_cache = Arc::new(RoPECache::new(&BitNetBlock::rope_config(&cfg)));
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let weights = loader.load_layer(i)
                .map_err(|e| format!("layer {i}: {e}"))?;
            layers.push(BitNetBlock::from_weights_shared_rope(weights, &cfg, Arc::clone(&rope_cache)));
            if (i + 1) % 5 == 0 || i + 1 == cfg.num_hidden_layers {
                println!("  loaded {}/{} layers", i + 1, cfg.num_hidden_layers);
            }
        }

        Ok(Self { config: cfg, embed_tokens, final_norm, layers })
    }

    /// Number of transformer layers (from config; layers are not held in RAM).
    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// Forward pass: token IDs → logits `[seq_len, vocab_size]`.
    ///
    /// All layers are already in RAM — no disk I/O on this call.
    pub fn forward(&self, token_ids: &[u32]) -> Array2<f32> {
        let seq_len = token_ids.len();
        let hidden_size = self.config.hidden_size;

        let mut x = Array2::<f32>::zeros((seq_len, hidden_size));
        for (i, &tid) in token_ids.iter().enumerate() {
            x.row_mut(i).assign(&self.embed_tokens.row(tid as usize));
        }

        let positions: Vec<usize> = (0..seq_len).collect();
        for block in &self.layers {
            x = block.forward(&x, &positions);
        }

        x = self.final_norm.forward(&x);
        x.dot(&self.embed_tokens.t())
    }

    /// Greedy autoregressive generation — O(n²) reference implementation.
    ///
    /// Runs a full forward pass (streaming all layers) at every step.
    /// Use `generate_cached` to avoid recomputing attention for prior tokens.
    ///
    /// Returns the full sequence (prompt + generated tokens).
    pub fn generate(&self, prompt_ids: &[u32], max_new_tokens: usize, eos_token_id: u32) -> Vec<u32> {
        let mut tokens: Vec<u32> = prompt_ids.to_vec();

        for _ in 0..max_new_tokens {
            let logits = self.forward(&tokens);
            let next_token = argmax(logits.row(tokens.len() - 1).iter()) as u32;
            tokens.push(next_token);
            if next_token == eos_token_id { break; }
        }

        tokens
    }

    /// Greedy autoregressive generation with KV cache.
    ///
    /// Prefills the KV cache with the prompt in one streaming pass, then
    /// each decode step processes only the single new token — reducing
    /// attention computation from O(n) to O(1) per layer per step.
    ///
    /// Disk I/O cost per step is unchanged (all layers still streamed), but
    /// each layer processes a [1, hidden] input instead of [n, hidden],
    /// making matmuls and attention significantly cheaper at longer contexts.
    ///
    /// Returns the full sequence (prompt + generated tokens).
    pub fn generate_cached(&self, prompt_ids: &[u32], max_new_tokens: usize, eos_token_id: u32) -> Vec<u32> {
        let mut tokens: Vec<u32> = prompt_ids.to_vec();
        if max_new_tokens == 0 {
            return tokens;
        }
        let mut kv_cache = BitNetKVCache::new(self.config.num_hidden_layers);

        // Prefill: process full prompt, populate KV cache
        let prefill_positions: Vec<usize> = (0..tokens.len()).collect();
        let logits = self.forward_cached(&tokens, &prefill_positions, &mut kv_cache, true);
        let next_token = argmax(logits.row(tokens.len() - 1).iter()) as u32;
        tokens.push(next_token);
        if next_token == eos_token_id { return tokens; }

        // Decode: one new token at a time
        for _ in 1..max_new_tokens {
            let pos = tokens.len() - 1;
            let logits = self.forward_cached(&tokens[pos..], &[pos], &mut kv_cache, false);
            let next_token = argmax(logits.row(0).iter()) as u32;
            tokens.push(next_token);
            if next_token == eos_token_id { break; }
        }

        tokens
    }

    /// Forward pass with KV cache — all layers already in RAM.
    fn forward_cached(
        &self,
        token_ids: &[u32],
        positions: &[usize],
        kv_cache: &mut BitNetKVCache,
        is_prefill: bool,
    ) -> Array2<f32> {
        let seq_len = token_ids.len();
        let hidden_size = self.config.hidden_size;

        let mut x = Array2::<f32>::zeros((seq_len, hidden_size));
        for (i, &tid) in token_ids.iter().enumerate() {
            x.row_mut(i).assign(&self.embed_tokens.row(tid as usize));
        }

        for (block, layer_cache) in self.layers.iter().zip(kv_cache.layers.iter_mut()) {
            x = block.forward_cached(&x, positions, layer_cache, is_prefill);
        }

        x = self.final_norm.forward(&x);
        x.dot(&self.embed_tokens.t())
    }
}

// ============================================================================
// KV Cache
// ============================================================================

/// Per-layer KV cache storing post-RoPE key and value tensors.
///
/// Keys and values are stored at `n_kv_heads` resolution (not GQA-expanded).
/// GQA head expansion happens at attention time.
///
/// Indexed as `k[seq_pos][kv_head][head_dim]`.
pub struct LayerKVCache {
    /// Cached key vectors — post-RoPE, at n_kv_heads resolution.
    pub k: Vec<Vec<Vec<f32>>>,  // [seq_pos][kv_head][head_dim]
    /// Cached value vectors — at n_kv_heads resolution.
    pub v: Vec<Vec<Vec<f32>>>,  // [seq_pos][kv_head][head_dim]
}

impl LayerKVCache {
    /// Create an empty cache for one layer.
    pub fn new() -> Self {
        Self { k: Vec::new(), v: Vec::new() }
    }

    /// Number of cached sequence positions.
    pub fn len(&self) -> usize {
        self.k.len()
    }

    /// True if no positions have been cached yet.
    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    /// Append one new position's K and V tensors.
    ///
    /// `k_row` and `v_row` are shaped `[n_kv_heads][head_dim]`.
    pub fn append(&mut self, k_row: Vec<Vec<f32>>, v_row: Vec<Vec<f32>>) {
        self.k.push(k_row);
        self.v.push(v_row);
    }
}

impl Default for LayerKVCache {
    fn default() -> Self { Self::new() }
}

/// Full-model KV cache: one `LayerKVCache` per transformer layer.
pub struct BitNetKVCache {
    pub layers: Vec<LayerKVCache>,
}

impl BitNetKVCache {
    /// Create an empty cache sized for `n_layers` transformer layers.
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| LayerKVCache::new()).collect(),
        }
    }
}

// ============================================================================
// Shape helpers
// ============================================================================

/// Reshape [seq, n_heads * head_dim] → [batch=1, n_heads, seq, head_dim]
fn reshape_to_4d(
    x: &Array2<f32>,
    batch: usize,
    n_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Array4<f32> {
    assert_eq!(batch, 1);
    let data: Vec<f32> = x.iter().cloned().collect();
    // x is [seq, n_heads * head_dim], we want [1, n_heads, seq, head_dim]
    // Reorder: iterate seq first, then heads — need transpose
    let mut out = Array4::<f32>::zeros((batch, n_heads, seq_len, head_dim));
    for s in 0..seq_len {
        for h in 0..n_heads {
            for d in 0..head_dim {
                out[[0, h, s, d]] = data[s * (n_heads * head_dim) + h * head_dim + d];
            }
        }
    }
    out
}

/// Reshape [1, n_heads, seq, head_dim] → [seq, n_heads * head_dim]
fn reshape_from_4d(x: &Array4<f32>, seq_len: usize, n_heads_times_head_dim: usize) -> Array2<f32> {
    let n_heads = x.shape()[1];
    let head_dim = x.shape()[3];
    let mut out = Array2::<f32>::zeros((seq_len, n_heads_times_head_dim));
    for s in 0..seq_len {
        for h in 0..n_heads {
            for d in 0..head_dim {
                out[[s, h * head_dim + d]] = x[[0, h, s, d]];
            }
        }
    }
    out
}

/// Reshape [seq, n * head_dim] → [seq, n, head_dim]
fn reshape_3d(x: &Array2<f32>, seq_len: usize, n: usize, head_dim: usize) -> Vec<Vec<Vec<f32>>> {
    let mut out = vec![vec![vec![0.0f32; head_dim]; n]; seq_len];
    for s in 0..seq_len {
        for h in 0..n {
            for d in 0..head_dim {
                out[s][h][d] = x[[s, h * head_dim + d]];
            }
        }
    }
    out
}

/// Expand KV heads for GQA: [seq, n_kv, d] → [seq, n_kv * kv_per_q, d]
fn expand_kv_heads(kv: &Vec<Vec<Vec<f32>>>, kv_per_q: usize) -> Vec<Vec<Vec<f32>>> {
    let seq_len = kv.len();
    let n_kv = kv[0].len();
    let head_dim = kv[0][0].len();
    let n_expanded = n_kv * kv_per_q;

    let mut out = vec![vec![vec![0.0f32; head_dim]; n_expanded]; seq_len];
    for s in 0..seq_len {
        for kv_h in 0..n_kv {
            for rep in 0..kv_per_q {
                out[s][kv_h * kv_per_q + rep] = kv[s][kv_h].clone();
            }
        }
    }
    out
}

/// Causal scaled dot-product attention on Vec<Vec<Vec<f32>>> [seq, heads, d].
fn causal_sdpa(
    q: &Vec<Vec<Vec<f32>>>,
    k: &Vec<Vec<Vec<f32>>>,
    v: &Vec<Vec<Vec<f32>>>,
    head_dim: usize,
) -> Vec<Vec<Vec<f32>>> {
    let seq_len = q.len();
    let n_heads = q[0].len();
    let scale = (head_dim as f32).sqrt().recip();

    let mut out = vec![vec![vec![0.0f32; head_dim]; n_heads]; seq_len];

    for h in 0..n_heads {
        for i in 0..seq_len {
            // Compute attention scores for query position i (causal: keys 0..=i)
            let mut scores = vec![0.0f32; i + 1];
            for j in 0..=i {
                let dot: f32 = (0..head_dim).map(|d| q[i][h][d] * k[j][h][d]).sum();
                scores[j] = dot * scale;
            }

            // Softmax over causal window
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_scores: Vec<f32> = scores.iter().map(|&s| (s - max_score).exp()).collect();
            let sum_exp: f32 = exp_scores.iter().sum();
            let attn_weights: Vec<f32> = exp_scores.iter().map(|&e| e / sum_exp).collect();

            // Weighted sum of values
            for d in 0..head_dim {
                let val: f32 = (0..=i).map(|j| attn_weights[j] * v[j][h][d]).sum();
                out[i][h][d] = val;
            }
        }
    }

    out
}

/// Flatten [seq, n_heads, head_dim] → [seq, n_heads * head_dim]
fn flatten_heads(x: &Vec<Vec<Vec<f32>>>, seq_len: usize, total_dim: usize) -> Array2<f32> {
    let n_heads = x[0].len();
    let head_dim = x[0][0].len();
    let mut out = Array2::<f32>::zeros((seq_len, total_dim));
    for s in 0..seq_len {
        for h in 0..n_heads {
            for d in 0..head_dim {
                out[[s, h * head_dim + d]] = x[s][h][d];
            }
        }
    }
    out
}

/// Per-token INT8 activation quantization (BitNet ActQuant).
///
/// For each token (row), computes `scale = 127 / max(|x|, 1e-5)`, rounds
/// to the nearest integer in \[-128, 127\], then rescales back to float.
/// This matches `activation_quant` in `transformers/integrations/bitnet.py`.
///
/// Without this, `relu²` in the FFN causes unbounded activation growth across layers.
/// Single-query scaled dot-product attention against a KV cache.
///
/// Used during the decode phase: one query attending to all `cache_len`
/// cached positions.  No causal mask needed — a single query is always
/// the last position and may attend to everything.
///
/// # Arguments
/// * `q`       - Query vector `[head_dim]`
/// * `k_cache` - Cached keys `[cache_len][head_dim]`
/// * `v_cache` - Cached values `[cache_len][head_dim]`
/// * `head_dim`- Dimension of each head
///
/// # Returns
/// Attention-weighted sum `[head_dim]`
pub(crate) fn decode_sdpa(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    head_dim: usize,
) -> Vec<f32> {
    let _cache_len = k_cache.len();
    let scale = (head_dim as f32).sqrt().recip();

    // Compute scaled dot-product scores
    let mut scores: Vec<f32> = k_cache
        .iter()
        .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();

    // Softmax
    let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f32;
    for s in &mut scores {
        *s = (*s - max_s).exp();
        sum_exp += *s;
    }
    for s in &mut scores {
        *s /= sum_exp;
    }

    // Weighted sum of values
    let mut out = vec![0.0f32; head_dim];
    for (j, w) in scores.iter().enumerate() {
        for d in 0..head_dim {
            out[d] += w * v_cache[j][d];
        }
    }
    out
}

/// Greedy argmax over an iterator of f32 values.  Returns the index of the
/// maximum element.
fn argmax<'a>(iter: impl Iterator<Item = &'a f32>) -> usize {
    iter.enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn act_quant(x: &Array2<f32>) -> Array2<f32> {
    let mut out = x.clone();
    for i in 0..x.nrows() {
        let max_abs = x.row(i).iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-5);
        let scale = 127.0 / max_abs;
        for j in 0..x.ncols() {
            out[[i, j]] = (x[[i, j]] * scale).round().clamp(-128.0, 127.0) / scale;
        }
    }
    out
}

/// Squared ReLU: max(0, x)²
#[inline]
fn relu2(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu2_positive() {
        assert!((relu2(2.0) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_relu2_zero() {
        assert_eq!(relu2(0.0), 0.0);
    }

    #[test]
    fn test_relu2_negative() {
        assert_eq!(relu2(-3.0), 0.0);
    }

    #[test]
    fn test_bitnet_config_from_json() {
        let json = r#"{
            "hidden_size": 2560,
            "num_hidden_layers": 30,
            "num_attention_heads": 20,
            "num_key_value_heads": 5,
            "intermediate_size": 6912,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": true
        }"#;
        let cfg = BitNetConfig::from_json(json).unwrap();
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.num_hidden_layers, 30);
        assert_eq!(cfg.num_key_value_heads, 5);
        assert_eq!(cfg.head_dim, 128); // 2560 / 20
        assert_eq!(cfg.vocab_size, 128256);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1.0);
        assert!(cfg.tie_word_embeddings);
    }

    #[test]
    fn test_bitnet_config_head_dim() {
        let json = r#"{
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "intermediate_size": 1024,
            "vocab_size": 1000,
            "rms_norm_eps": 1e-6
        }"#;
        let cfg = BitNetConfig::from_json(json).unwrap();
        assert_eq!(cfg.head_dim, 64); // 512 / 8
    }

    #[test]
    fn test_unpack_all_zero_weight() {
        // Bit value 1 (0b01) → ternary 0. All-ones byte = 0b01_01_01_01 = 0x55
        let bytes = vec![0x55u8; 4];
        let out = unpack_u8_ternary(&bytes, 1, 4, 1.0);
        assert_eq!(out.dim(), (4, 4));
        for v in out.iter() {
            assert_eq!(*v, 0.0, "0b01 should decode to 0");
        }
    }

    #[test]
    fn test_unpack_positive() {
        // Bit value 2 (0b10) → ternary +1 → +scale.
        // scale=2.0 → effective weight = +2.0
        let bytes = vec![0xAAu8; 1];
        let out = unpack_u8_ternary(&bytes, 1, 1, 2.0);
        assert_eq!(out.dim(), (4, 1));
        for v in out.iter() {
            assert!((v - 2.0).abs() < 1e-6, "expected +2.0, got {}", v);
        }
    }

    #[test]
    fn test_unpack_negative() {
        // Bit value 0 (0b00) → ternary -1 → -scale.
        // scale=3.0 → effective weight = -3.0
        let bytes = vec![0x00u8; 1];
        let out = unpack_u8_ternary(&bytes, 1, 1, 3.0);
        assert_eq!(out.dim(), (4, 1));
        for v in out.iter() {
            assert!((v + 3.0).abs() < 1e-6, "expected -3.0, got {}", v);
        }
    }

    #[test]
    fn test_unpack_mixed() {
        // LSB-first: bits[1:0]=k0, bits[3:2]=k1, bits[5:4]=k2, bits[7:6]=k3
        // Want: k0=0 (bit=1), k1=+1 (bit=2), k2=-1 (bit=0), k3=+1 (bit=2)
        // byte = (2 << 6) | (0 << 4) | (2 << 2) | (1 << 0)
        //      = 128 | 0 | 8 | 1 = 0b10_00_10_01 = 0x89
        let byte = 0x89u8;
        let out = unpack_u8_ternary(&[byte], 1, 1, 1.0);
        assert_eq!(out.dim(), (4, 1));
        assert_eq!(out[[0, 0]], 0.0,  "k0: bit=01 → 0");
        assert!((out[[1, 0]] - 1.0).abs() < 1e-6, "k1: bit=10 → +1");
        assert!((out[[2, 0]] + 1.0).abs() < 1e-6, "k2: bit=00 → -1");
        assert!((out[[3, 0]] - 1.0).abs() < 1e-6, "k3: bit=10 → +1");
    }

    #[test]
    fn test_unpack_shape_multi_row_col() {
        // 2 packed rows × 3 cols → 8 logical rows × 3 cols
        let bytes = vec![0u8; 6]; // 2 * 3
        let out = unpack_u8_ternary(&bytes, 2, 3, 1.0);
        assert_eq!(out.dim(), (8, 3));
    }

    #[test]
    fn test_expand_kv_heads() {
        // 2 tokens, 2 kv heads, head_dim=4, kv_per_q=2 → 2 tokens, 4 q heads
        let kv: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
            vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]],
        ];
        let expanded = expand_kv_heads(&kv, 2);
        assert_eq!(expanded.len(), 2);
        assert_eq!(expanded[0].len(), 4);
        // head 0 and 1 in expanded should both equal kv head 0
        assert_eq!(expanded[0][0], expanded[0][1]);
        assert_eq!(expanded[0][0], vec![1.0, 0.0, 0.0, 0.0]);
        // head 2 and 3 should equal kv head 1
        assert_eq!(expanded[0][2], expanded[0][3]);
        assert_eq!(expanded[0][2], vec![0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_causal_sdpa_single_token() {
        let head_dim = 4;
        let q = vec![vec![vec![1.0f32, 0.0, 0.0, 0.0]]]; // [1 seq, 1 head, 4 dim]
        let k = vec![vec![vec![1.0f32, 0.0, 0.0, 0.0]]];
        let v = vec![vec![vec![0.5f32, 0.5, 0.5, 0.5]]];
        let out = causal_sdpa(&q, &k, &v, head_dim);
        // Single token: attention is trivially 1.0 on itself
        for d in 0..head_dim {
            assert!((out[0][0][d] - 0.5).abs() < 1e-5);
        }
    }

    // -------------------------------------------------------------------------
    // LayerKVCache tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_layer_kv_cache_starts_empty() {
        let cache = LayerKVCache::new();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_layer_kv_cache_append_increases_len() {
        let mut cache = LayerKVCache::new();
        let n_kv_heads = 2;
        let head_dim = 4;

        // Build one K row and one V row: [n_kv_heads][head_dim]
        let k_row: Vec<Vec<f32>> = vec![vec![1.0, 0.0, 0.0, 0.0]; n_kv_heads];
        let v_row: Vec<Vec<f32>> = vec![vec![0.5, 0.5, 0.5, 0.5]; n_kv_heads];
        cache.append(k_row.clone(), v_row.clone());
        assert_eq!(cache.len(), 1);

        cache.append(k_row, v_row);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_layer_kv_cache_stores_values_correctly() {
        let mut cache = LayerKVCache::new();
        let k_row = vec![vec![1.0f32, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
        let v_row = vec![vec![0.1f32, 0.2, 0.3, 0.4], vec![0.5, 0.6, 0.7, 0.8]];
        cache.append(k_row.clone(), v_row.clone());

        assert_eq!(cache.k[0], k_row);
        assert_eq!(cache.v[0], v_row);
    }

    // -------------------------------------------------------------------------
    // BitNetKVCache tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_bitnet_kv_cache_correct_layer_count() {
        let cache = BitNetKVCache::new(30);
        assert_eq!(cache.layers.len(), 30);
    }

    #[test]
    fn test_bitnet_kv_cache_all_layers_start_empty() {
        let cache = BitNetKVCache::new(5);
        for layer in &cache.layers {
            assert_eq!(layer.len(), 0);
        }
    }

    // -------------------------------------------------------------------------
    // decode_sdpa tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_decode_sdpa_single_cached_position() {
        // One cached position — attention weight is 1.0, output must equal v[0]
        let head_dim = 4;
        let q = vec![1.0f32, 0.0, 0.0, 0.0];
        let k_cache = vec![vec![1.0f32, 0.0, 0.0, 0.0]]; // perfect match
        let v_cache = vec![vec![0.25f32, 0.5, 0.75, 1.0]];

        let out = decode_sdpa(&q, &k_cache, &v_cache, head_dim);
        assert_eq!(out.len(), head_dim);
        for d in 0..head_dim {
            assert!((out[d] - v_cache[0][d]).abs() < 1e-5,
                "d={d}: expected {}, got {}", v_cache[0][d], out[d]);
        }
    }

    #[test]
    fn test_decode_sdpa_two_equal_score_positions() {
        // Two cached positions with identical dot products → equal weights → output = average of v
        let head_dim = 4;
        let q       = vec![1.0f32, 0.0, 0.0, 0.0];
        let k_cache = vec![vec![1.0f32, 0.0, 0.0, 0.0], // same score as q
                           vec![1.0f32, 0.0, 0.0, 0.0]];
        let v_cache = vec![vec![0.0f32, 0.0, 0.0, 0.0],
                           vec![2.0f32, 2.0, 2.0, 2.0]];

        let out = decode_sdpa(&q, &k_cache, &v_cache, head_dim);
        for d in 0..head_dim {
            assert!((out[d] - 1.0).abs() < 1e-5,
                "d={d}: expected 1.0 (avg of 0 and 2), got {}", out[d]);
        }
    }

    #[test]
    fn test_decode_sdpa_matches_causal_sdpa_last_row() {
        // Build a 3-token causal_sdpa scenario, then verify decode_sdpa produces
        // the same output for the last query as causal_sdpa's last-position row.
        let head_dim = 4;
        let scale = (head_dim as f32).sqrt().recip();

        // 3 queries/keys/values, 1 head
        let q3: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![1.0, 0.0, 0.0, 0.0]],
            vec![vec![0.0, 1.0, 0.0, 0.0]],
            vec![vec![0.0, 0.0, 1.0, 0.0]],
        ];
        let k3 = q3.clone();
        let v3: Vec<Vec<Vec<f32>>> = vec![
            vec![vec![1.0, 1.0, 1.0, 1.0]],
            vec![vec![2.0, 2.0, 2.0, 2.0]],
            vec![vec![3.0, 3.0, 3.0, 3.0]],
        ];

        // causal_sdpa reference output for the last token (index 2)
        let full_out = causal_sdpa(&q3, &k3, &v3, head_dim);
        let expected = &full_out[2][0]; // last token, head 0

        // decode_sdpa: last query against all 3 cached K/V positions
        let q_vec = vec![0.0f32, 0.0, 1.0, 0.0];
        let k_flat: Vec<Vec<f32>> = k3.iter().map(|t| t[0].clone()).collect();
        let v_flat: Vec<Vec<f32>> = v3.iter().map(|t| t[0].clone()).collect();
        let decode_out = decode_sdpa(&q_vec, &k_flat, &v_flat, head_dim);

        for d in 0..head_dim {
            assert!((decode_out[d] - expected[d]).abs() < 1e-5,
                "d={d}: causal={}, decode={}", expected[d], decode_out[d]);
        }
    }
}
