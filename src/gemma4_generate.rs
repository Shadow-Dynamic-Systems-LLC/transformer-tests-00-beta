//! Gemma 4 text generation implementation
//!
//! This module provides a simple implementation of text generation for Gemma-style models,
//! including configuration, sampling, and a minimal model implementation for testing.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ndarray::{s, Array1, Array2, Axis};
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::gemma4::{Gemma4Block, Gemma4Loader, Gemma4TextConfig, LayerType};
use crate::weight_loader::LoadError;

/// Configuration for text generation
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub eos_token_id: u32,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0,
            top_k: 0,
            eos_token_id: 1,
            seed: 42,
        }
    }
}

impl GenerationConfig {
    /// Create a greedy generation config with specified max tokens
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            temperature: 0.0,
            top_k: 0,
            eos_token_id: 1,
            seed: 42,
        }
    }

    /// Set temperature for sampling
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set top-k filtering
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Set end-of-sequence token ID
    pub fn with_eos(mut self, eos_token_id: u32) -> Self {
        self.eos_token_id = eos_token_id;
        self
    }

    /// Set the deterministic RNG seed used for non-greedy sampling.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

pub fn load_recommended_generation_config(
    model_dir: &Path,
    max_new_tokens: usize,
) -> GenerationConfig {
    let mut config = GenerationConfig::greedy(max_new_tokens);
    let path = model_dir.join("generation_config.json");
    let body = match fs::read_to_string(&path) {
        Ok(body) => body,
        Err(_) => return config,
    };

    let recommendations = match serde_json::from_str::<serde_json::Value>(&body) {
        Ok(value) => value,
        Err(_) => return config,
    };

    if let Some(top_k) = parse_usize_field(&recommendations, "top_k") {
        config = config.with_top_k(top_k);
    }

    if let Some(temperature) = recommendations
        .get("temperature")
        .and_then(|value| value.as_f64())
    {
        config = config.with_temperature(temperature as f32);
    }

    if let Some(eos_token_id) = parse_u32_field(&recommendations, "eos_token_id") {
        config = config.with_eos(eos_token_id);
    }

    if recommendations
        .get("do_sample")
        .and_then(|value| value.as_bool())
        == Some(false)
    {
        config = config.with_temperature(0.0);
    }

    config
}

/// Sample the next token from logits given generation configuration
pub fn sample_next_token(logits: &Array1<f32>, cfg: &GenerationConfig) -> u32 {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    sample_next_token_with_rng(logits, cfg, &mut rng)
}

fn sample_next_token_with_rng(
    logits: &Array1<f32>,
    cfg: &GenerationConfig,
    rng: &mut StdRng,
) -> u32 {
    // Greedy sampling for near-zero temperature
    if cfg.temperature <= 1e-6 {
        return argmax(logits) as u32;
    }

    // Scale logits by temperature
    let scaled_logits = logits / cfg.temperature;

    // Apply top-k filtering if enabled
    let filtered_logits = if cfg.top_k > 0 && cfg.top_k < logits.len() {
        apply_top_k_filter(&scaled_logits, cfg.top_k)
    } else {
        scaled_logits
    };

    let max = filtered_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let probabilities: Vec<f64> = filtered_logits
        .iter()
        .map(|&value| {
            if value.is_finite() {
                ((value - max).exp()) as f64
            } else {
                0.0
            }
        })
        .collect();
    match WeightedIndex::new(&probabilities) {
        Ok(distribution) => distribution.sample(rng) as u32,
        Err(_) => argmax(&filtered_logits) as u32,
    }
}

fn parse_u32_field(value: &serde_json::Value, key: &str) -> Option<u32> {
    parse_u32_value(value.get(key)?)
}

fn parse_u32_value(value: &serde_json::Value) -> Option<u32> {
    match value {
        serde_json::Value::Number(number) => {
            number.as_u64().and_then(|value| u32::try_from(value).ok())
        }
        serde_json::Value::Array(values) => values.first().and_then(parse_u32_value),
        _ => None,
    }
}

fn parse_usize_field(value: &serde_json::Value, key: &str) -> Option<usize> {
    value
        .get(key)
        .and_then(|value| value.as_u64())
        .and_then(|value| usize::try_from(value).ok())
}

/// Apply top-k filtering to logits
fn apply_top_k_filter(logits: &Array1<f32>, k: usize) -> Array1<f32> {
    let mut indexed_logits: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &val)| (i, val))
        .collect();

    // Sort by logit value in descending order
    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Create filtered logits with -inf for non-top-k tokens
    let mut filtered = Array1::from_elem(logits.len(), f32::NEG_INFINITY);
    for &(idx, _) in indexed_logits.iter().take(k.min(indexed_logits.len())) {
        filtered[idx] = logits[idx];
    }

    filtered
}

/// Find the index of the maximum element in an array
fn argmax(arr: &Array1<f32>) -> usize {
    arr.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

/// Apply RMS normalization to each row of a matrix
fn rms_norm(input: &Array2<f32>, weight: &Array1<f32>, eps: f32) -> Array2<f32> {
    let mut output = Array2::zeros(input.raw_dim());

    for (i, row) in input.axis_iter(Axis(0)).enumerate() {
        // Compute RMS
        let mean_sq = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
        let rms = (mean_sq + eps).sqrt();

        // Normalize and scale
        for (j, &x) in row.iter().enumerate() {
            output[[i, j]] = (x / rms) * weight[j];
        }
    }

    output
}

/// A minimal Gemma 4 model implementation for testing
pub struct TinyGemma4Model {
    pub embed_tokens: Array2<f32>, // [vocab, hidden]
    pub blocks: Vec<Box<dyn Fn(&Array2<f32>) -> Array2<f32> + Send + Sync>>, // transformer blocks
    pub final_norm_weight: Array1<f32>, // [hidden]
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub logit_softcap: Option<f32>,
}

impl TinyGemma4Model {
    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Get hidden size
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Forward pass through the model
    pub fn forward(&self, token_ids: &[u32]) -> Array2<f32> {
        let seq_len = token_ids.len();

        // 1. Embedding: gather rows from embed_tokens for each token_id
        let mut hidden = Array2::zeros((seq_len, self.hidden_size));
        for (i, &token_id) in token_ids.iter().enumerate() {
            let token_idx = token_id as usize;
            if token_idx < self.vocab_size {
                for j in 0..self.hidden_size {
                    hidden[[i, j]] = self.embed_tokens[[token_idx, j]];
                }
            }
        }

        // 2. Scale by sqrt(hidden_size) - Gemma embedding scale
        let scale = (self.hidden_size as f32).sqrt();
        hidden *= scale;

        // 3. Apply transformer blocks
        for block in &self.blocks {
            hidden = block(&hidden);
        }

        // 4. Apply final RMS normalization
        hidden = rms_norm(&hidden, &self.final_norm_weight, 1e-6);

        // 5. Compute logits: hidden @ embed_tokens.T
        let mut logits = Array2::zeros((seq_len, self.vocab_size));
        for i in 0..seq_len {
            for j in 0..self.vocab_size {
                let mut sum = 0.0;
                for k in 0..self.hidden_size {
                    sum += hidden[[i, k]] * self.embed_tokens[[j, k]];
                }
                logits[[i, j]] = sum;
            }
        }

        // 6. Apply logit soft-capping if configured
        if let Some(cap) = self.logit_softcap {
            for logit in logits.iter_mut() {
                let scaled = *logit / cap;
                let clamped_tanh = scaled.tanh().clamp(-0.99999, 0.99999);
                *logit = cap * clamped_tanh;
            }
        }

        logits
    }

    /// Generate text given input tokens and configuration
    pub fn generate(&self, input_ids: &[u32], cfg: &GenerationConfig) -> Vec<u32> {
        let mut tokens = input_ids.to_vec();
        let mut rng = StdRng::seed_from_u64(cfg.seed);

        for _ in 0..cfg.max_new_tokens {
            // Forward pass to get logits
            let logits = self.forward(&tokens);

            // Get last token's logits
            let seq_len = logits.shape()[0];
            let last_logits = logits.row(seq_len - 1).to_owned();

            // Sample next token
            let next_token = sample_next_token_with_rng(&last_logits, cfg, &mut rng);

            // Add to sequence
            tokens.push(next_token);

            // Check for EOS
            if next_token == cfg.eos_token_id {
                break;
            }
        }

        tokens
    }
}

/// Incremental-decode state for [`Gemma4Model`]: one FP32 K/V slot per block
/// covering every token processed so far. KV-shared blocks keep `None`.
pub struct Gemma4KvCache {
    layers: Vec<Option<(Array2<f32>, Array2<f32>)>>,
    len: usize,
}

impl Gemma4KvCache {
    /// Number of token positions already in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Complete Gemma 4 text model assembled from real loaded transformer blocks.
pub struct Gemma4Model {
    embed_tokens: Array2<f32>,
    embed_tokens_per_layer: Option<Array2<f32>>,
    per_layer_model_projection: Option<Array2<f32>>,
    per_layer_projection_norm: Option<Array1<f32>>,
    blocks: Vec<Gemma4Block>,
    final_norm_weight: Array1<f32>,
    config: Gemma4TextConfig,
    logit_softcap: Option<f32>,
}

impl Gemma4Model {
    /// Load and assemble every text layer from a Gemma 4 model directory.
    pub fn from_dir(dir: &Path) -> Result<Self, LoadError> {
        let loader = Gemma4Loader::open(dir)?;
        Self::from_loader(&loader)
    }

    /// Assemble a model from an already-inspected loader.
    pub fn from_loader(loader: &Gemma4Loader) -> Result<Self, LoadError> {
        let config = loader.config.text_config.clone();
        let logit_softcap = config.final_logit_softcap;
        let embed_tokens = loader.load_embed_tokens()?;
        let embed_tokens_per_layer = loader.load_embed_tokens_per_layer().ok();
        let per_layer_model_projection = loader.load_per_layer_model_projection().ok();
        let per_layer_projection_norm = loader.load_per_layer_projection_norm().ok();
        let final_norm_weight = loader.load_final_norm()?;
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            blocks.push(Gemma4Block::from_weights(
                loader.load_layer(layer)?,
                &config,
            ));
        }
        Ok(Self {
            embed_tokens,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_norm,
            blocks,
            final_norm_weight,
            config,
            logit_softcap,
        })
    }

    /// Construct from in-memory parts, primarily for deterministic tests.
    pub fn from_parts(
        embed_tokens: Array2<f32>,
        blocks: Vec<Gemma4Block>,
        final_norm_weight: Array1<f32>,
        config: Gemma4TextConfig,
    ) -> Result<Self, String> {
        let logit_softcap = config.final_logit_softcap;
        if embed_tokens.dim() != (config.vocab_size, config.hidden_size) {
            return Err("embedding shape does not match config".to_string());
        }
        if final_norm_weight.len() != config.hidden_size {
            return Err("final norm shape does not match config".to_string());
        }
        if blocks.len() != config.num_hidden_layers {
            return Err("block count does not match config".to_string());
        }
        Ok(Self {
            embed_tokens,
            embed_tokens_per_layer: None,
            per_layer_model_projection: None,
            per_layer_projection_norm: None,
            blocks,
            final_norm_weight,
            config,
            logit_softcap,
        })
    }

    pub fn with_logit_softcap(mut self, softcap: Option<f32>) -> Self {
        self.logit_softcap = softcap;
        self
    }

    pub fn config(&self) -> &Gemma4TextConfig {
        &self.config
    }

    /// Run embedding, every real transformer block, final norm, and tied LM head
    /// over the whole sequence with no cache (the parity reference for
    /// [`Self::forward_with_cache`]).
    pub fn forward(&self, token_ids: &[u32]) -> Result<Array2<f32>, String> {
        let mut hidden = self.embed(token_ids)?;
        let per_layer_input = self.compute_per_layer_inputs(token_ids, &hidden);
        let mut shared_kv_states: HashMap<LayerType, (Array2<f32>, Array2<f32>)> = HashMap::new();
        for block in &self.blocks {
            let per_layer_input = per_layer_input
                .as_ref()
                .and_then(|inputs| inputs.get(block.layer_idx()))
                .and_then(|value| value.as_ref());
            hidden = block.forward_with_context(&hidden, per_layer_input, &mut shared_kv_states);
        }
        Ok(self.lm_head(hidden))
    }

    /// Empty cache sized for this model's blocks.
    pub fn new_cache(&self) -> Gemma4KvCache {
        Gemma4KvCache {
            layers: vec![None; self.blocks.len()],
            len: 0,
        }
    }

    /// Process `token_ids` as the tokens at positions `cache.len()..`,
    /// appending their K/V to `cache`. Returns logits for the new tokens only.
    pub fn forward_with_cache(
        &self,
        token_ids: &[u32],
        cache: &mut Gemma4KvCache,
    ) -> Result<Array2<f32>, String> {
        if cache.layers.len() != self.blocks.len() {
            return Err(format!(
                "cache has {} layer slots, model has {} blocks",
                cache.layers.len(),
                self.blocks.len()
            ));
        }
        let mut hidden = self.embed(token_ids)?;
        let per_layer_input = self.compute_per_layer_inputs(token_ids, &hidden);
        let mut shared_kv_states: HashMap<LayerType, (Array2<f32>, Array2<f32>)> = HashMap::new();
        let pos_offset = cache.len;
        for (block, slot) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            let per_layer_input = per_layer_input
                .as_ref()
                .and_then(|inputs| inputs.get(block.layer_idx()))
                .and_then(|value| value.as_ref());
            let slot = if block.is_kv_shared_layer() {
                None
            } else {
                Some(slot)
            };
            hidden = block.forward_cached(
                &hidden,
                per_layer_input,
                &mut shared_kv_states,
                slot,
                pos_offset,
            );
        }
        cache.len += token_ids.len();
        Ok(self.lm_head(hidden))
    }

    fn embed(&self, token_ids: &[u32]) -> Result<Array2<f32>, String> {
        if token_ids.is_empty() {
            return Err("token_ids must not be empty".to_string());
        }
        let mut hidden = Array2::zeros((token_ids.len(), self.config.hidden_size));
        for (row, &token) in token_ids.iter().enumerate() {
            let token = token as usize;
            if token >= self.config.vocab_size {
                return Err(format!("token id {} exceeds vocabulary", token));
            }
            hidden.row_mut(row).assign(&self.embed_tokens.row(token));
        }
        hidden *= (self.config.hidden_size as f32).sqrt();
        Ok(hidden)
    }

    fn lm_head(&self, hidden: Array2<f32>) -> Array2<f32> {
        let hidden = rms_norm(&hidden, &self.final_norm_weight, self.config.rms_norm_eps);
        let mut logits = hidden.dot(&self.embed_tokens.t());
        if let Some(cap) = self.logit_softcap {
            logits.mapv_inplace(|value| cap * (value / cap).tanh());
        }
        logits
    }

    fn compute_per_layer_inputs(
        &self,
        token_ids: &[u32],
        hidden: &Array2<f32>,
    ) -> Option<Vec<Option<Array2<f32>>>> {
        let ple_dim = self.config.hidden_size_per_layer_input;
        if ple_dim == 0 || token_ids.is_empty() || hidden.nrows() == 0 {
            return None;
        }

        let (embed_tokens_per_layer, projection, projection_norm) = (
            self.embed_tokens_per_layer.as_ref()?,
            self.per_layer_model_projection.as_ref()?,
            self.per_layer_projection_norm.as_ref()?,
        );

        if token_ids.len() != hidden.nrows() {
            return None;
        }
        if projection_norm.len() != ple_dim || projection.ncols() != self.config.hidden_size {
            return None;
        }
        if projection.nrows() % ple_dim != 0 || projection.nrows() == 0 {
            return None;
        }
        if embed_tokens_per_layer.ncols() % ple_dim != 0 || embed_tokens_per_layer.ncols() == 0 {
            return None;
        }

        let projection_layer_count = projection.nrows() / ple_dim;
        let token_layer_count = embed_tokens_per_layer.ncols() / ple_dim;
        let per_layer_scale = (2f32).sqrt().recip();
        let token_scale = (ple_dim as f32).sqrt();

        let mut token_identity_total =
            Array2::zeros((token_ids.len(), embed_tokens_per_layer.ncols()));
        for (row, token_id) in token_ids.iter().enumerate() {
            let token = *token_id as usize;
            if token < embed_tokens_per_layer.nrows() {
                token_identity_total
                    .row_mut(row)
                    .assign(&embed_tokens_per_layer.row(token));
            }
        }
        token_identity_total.mapv_inplace(|value| value * token_scale);

        let mut context_projection =
            hidden.dot(&projection.t()) * (self.config.hidden_size as f32).sqrt().recip();
        for layer_idx in 0..projection_layer_count {
            let start = layer_idx * ple_dim;
            let end = start + ple_dim;
            let chunk = context_projection.slice(s![.., start..end]).to_owned();
            let chunk = rms_norm(&chunk, projection_norm, self.config.rms_norm_eps);
            context_projection
                .slice_mut(s![.., start..end])
                .assign(&chunk);
        }

        let share_token_input = token_layer_count == 1;
        let share_context_projection = projection_layer_count == 1;
        let mut outputs = Vec::with_capacity(self.config.num_hidden_layers);

        for layer_idx in 0..self.config.num_hidden_layers {
            let token_input = if share_token_input {
                Some(token_identity_total.slice(s![.., 0..ple_dim]).to_owned())
            } else if layer_idx < token_layer_count {
                let start = layer_idx * ple_dim;
                let end = start + ple_dim;
                Some(token_identity_total.slice(s![.., start..end]).to_owned())
            } else {
                None
            };
            let context_input = if share_context_projection {
                Some(context_projection.slice(s![.., 0..ple_dim]).to_owned())
            } else if layer_idx < projection_layer_count {
                let start = layer_idx * ple_dim;
                let end = start + ple_dim;
                Some(context_projection.slice(s![.., start..end]).to_owned())
            } else {
                None
            };

            let layer_input = match (token_input, context_input) {
                (Some(token), Some(context)) => Some((token + &context) * per_layer_scale),
                (Some(token), None) => Some(token * per_layer_scale),
                (None, Some(context)) => Some(context * per_layer_scale),
                (None, None) => None,
            };
            outputs.push(layer_input);
        }

        Some(outputs)
    }

    /// Autoregressive generation using greedy or seeded temperature/top-k sampling.
    /// Prefills the prompt once, then decodes one token per step through the KV cache.
    pub fn generate(&self, input_ids: &[u32], cfg: &GenerationConfig) -> Result<Vec<u32>, String> {
        if input_ids.is_empty() {
            return Err("input_ids must not be empty".to_string());
        }
        let mut tokens = input_ids.to_vec();
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        let mut cache = self.new_cache();
        for step in 0..cfg.max_new_tokens {
            let logits = if step == 0 {
                self.forward_with_cache(input_ids, &mut cache)?
            } else {
                self.forward_with_cache(&tokens[tokens.len() - 1..], &mut cache)?
            };
            let next = sample_next_token_with_rng(
                &logits.row(logits.nrows() - 1).to_owned(),
                cfg,
                &mut rng,
            );
            tokens.push(next);
            if next == cfg.eos_token_id {
                break;
            }
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4::{Gemma4Activation, Gemma4RopeConfig};
    use approx::assert_abs_diff_eq;

    fn tiny_model_with_ple(
        num_layers: usize,
        token_layer_sharing: bool,
        projection_layer_count: usize,
    ) -> Gemma4Model {
        let hidden_size = 4;
        let ple_dim = 2;
        let vocab_size = 2;

        let mut embeddings = Array2::zeros((vocab_size, hidden_size));
        for i in 0..vocab_size.min(hidden_size) {
            embeddings[[i, i]] = 1.0;
        }

        let layer_types = vec![LayerType::SlidingAttention; num_layers];
        let config = Gemma4TextConfig {
            hidden_size,
            num_hidden_layers: num_layers,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            num_global_key_value_heads: 2,
            head_dim: hidden_size / 2,
            global_head_dim: hidden_size / 2,
            intermediate_size: hidden_size,
            moe_intermediate_size: hidden_size,
            hidden_size_per_layer_input: ple_dim,
            vocab_size_per_layer_input: 2,
            num_experts: 0,
            top_k_experts: 0,
            enable_moe_block: false,
            attention_k_eq_v: false,
            hidden_activation: Gemma4Activation::Silu,
            num_kv_shared_layers: 0,
            use_double_wide_mlp: false,
            final_logit_softcap: None,
            sliding_window: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            sliding_rope: Gemma4RopeConfig::new(10000.0, 1.0),
            full_rope: Gemma4RopeConfig::full_default(),
            layer_types,
            vocab_size,
            tie_word_embeddings: true,
        };

        let mut model = Gemma4Model {
            embed_tokens: embeddings,
            embed_tokens_per_layer: None,
            per_layer_model_projection: None,
            per_layer_projection_norm: None,
            blocks: vec![],
            final_norm_weight: Array1::ones(hidden_size),
            config,
            logit_softcap: None,
        };

        let embed_cols = if token_layer_sharing {
            ple_dim
        } else {
            ple_dim * num_layers
        };
        let embed_rows = vocab_size;
        let mut embed_tokens_per_layer = Array2::zeros((embed_rows, embed_cols));
        if token_layer_sharing {
            embed_tokens_per_layer[[0, 0]] = 1.0;
            embed_tokens_per_layer[[0, 1]] = 2.0;
            embed_tokens_per_layer[[1, 0]] = 3.0;
            embed_tokens_per_layer[[1, 1]] = 4.0;
        } else {
            embed_tokens_per_layer[[0, 0]] = 1.0;
            embed_tokens_per_layer[[0, 1]] = 2.0;
            embed_tokens_per_layer[[0, 2]] = 3.0;
            embed_tokens_per_layer[[0, 3]] = 4.0;
            embed_tokens_per_layer[[1, 0]] = 5.0;
            embed_tokens_per_layer[[1, 1]] = 6.0;
            embed_tokens_per_layer[[1, 2]] = 7.0;
            embed_tokens_per_layer[[1, 3]] = 8.0;
        }

        model.embed_tokens_per_layer = Some(embed_tokens_per_layer);
        let projection = Array2::zeros((ple_dim * projection_layer_count, hidden_size));
        model.per_layer_model_projection = Some(projection);
        model.per_layer_projection_norm = Some(Array1::ones(ple_dim));

        model
    }

    fn assert_rows_close(a: &Array2<f32>, b: &Array2<f32>, tol: f32) {
        assert_eq!(a.dim(), b.dim());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_abs_diff_eq!(x, y, epsilon = tol);
        }
    }

    #[test]
    fn test_kv_cache_matches_full_recompute() {
        // Window 8 < sequence length so the sliding mask is exercised with
        // absolute positions; prefill of 3 then single-token decode steps.
        let model = tiny_model_with_ple(2, false, 2);
        let tokens: Vec<u32> = vec![0, 1, 1, 0, 1, 0, 0, 1, 1, 0];
        let full = model.forward(&tokens).unwrap();

        let mut cache = model.new_cache();
        let prefill = model.forward_with_cache(&tokens[..3], &mut cache).unwrap();
        assert_rows_close(&prefill, &full.slice(s![..3, ..]).to_owned(), 1e-5);
        for i in 3..tokens.len() {
            let step = model
                .forward_with_cache(&tokens[i..=i], &mut cache)
                .unwrap();
            assert_eq!(cache.len(), i + 1);
            assert_rows_close(&step, &full.slice(s![i..=i, ..]).to_owned(), 1e-5);
        }
    }

    #[test]
    fn test_generate_greedy_matches_uncached_reference() {
        let model = tiny_model_with_ple(2, false, 2);
        let cfg = GenerationConfig::greedy(4).with_eos(u32::MAX);
        let cached = model.generate(&[0, 1], &cfg).unwrap();
        let mut reference = vec![0u32, 1];
        for _ in 0..4 {
            let logits = model.forward(&reference).unwrap();
            reference.push(argmax(&logits.row(logits.nrows() - 1).to_owned()) as u32);
        }
        assert_eq!(cached, reference);
    }

    /// Real-checkpoint parity: `GEMMA4_MODEL_DIR=experiments/gemma-4-E2B-it cargo test --release
    /// --lib real_checkpoint_kv_cache_parity -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_checkpoint_kv_cache_parity() {
        let dir = std::env::var("GEMMA4_MODEL_DIR").expect("GEMMA4_MODEL_DIR unset");
        let model = Gemma4Model::from_dir(Path::new(&dir)).expect("load checkpoint");
        let tokens: Vec<u32> = vec![2, 3, 4, 106, 106];
        let full = model.forward(&tokens).unwrap();
        let mut cache = model.new_cache();
        let mut max_err = 0f32;
        let prefill = model.forward_with_cache(&tokens[..3], &mut cache).unwrap();
        for (x, y) in prefill.iter().zip(full.slice(s![..3, ..]).iter()) {
            max_err = max_err.max((x - y).abs());
        }
        for i in 3..tokens.len() {
            let step = model
                .forward_with_cache(&tokens[i..=i], &mut cache)
                .unwrap();
            for (x, y) in step.iter().zip(full.slice(s![i..=i, ..]).iter()) {
                max_err = max_err.max((x - y).abs());
            }
        }
        let last = full.row(full.nrows() - 1);
        let top1 = argmax(&full.row(0).to_owned());
        println!(
            "kv-cache parity max_abs_err={max_err:e} top1(pos0)={top1} last_max={}",
            last.iter().cloned().fold(f32::MIN, f32::max)
        );
        assert!(max_err < 1e-3, "max abs logit error {max_err}");
        let greedy = model
            .generate(&[2, 3, 4], &GenerationConfig::greedy(2).with_eos(u32::MAX))
            .unwrap();
        assert_eq!(greedy, vec![2, 3, 4, 106, 106]);
    }

    #[test]
    fn test_compute_per_layer_inputs_uses_flattened_per_layer_projection() {
        let model = tiny_model_with_ple(2, false, 2);
        let token_ids = vec![0, 1];
        let hidden = Array2::from_shape_vec((2, 4), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            .unwrap()
            .mapv(|v| v * 2.0);

        let per_layer = model.compute_per_layer_inputs(&token_ids, &hidden).unwrap();
        assert_eq!(per_layer.len(), 2);
        let per_layer: Vec<_> = per_layer.into_iter().flatten().collect();

        let scale =
            (model.config.hidden_size_per_layer_input as f32).sqrt() * (2f32).sqrt().recip();
        let expected_layer0 = Array2::from_shape_vec(
            (2, 2),
            vec![1.0 * scale, 2.0 * scale, 5.0 * scale, 6.0 * scale],
        )
        .unwrap();
        let expected_layer1 = Array2::from_shape_vec(
            (2, 2),
            vec![3.0 * scale, 4.0 * scale, 7.0 * scale, 8.0 * scale],
        )
        .unwrap();
        for (actual, expected) in per_layer[0].iter().zip(expected_layer0.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1e-6);
        }
        for (actual, expected) in per_layer[1].iter().zip(expected_layer1.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_compute_per_layer_inputs_shared_ple_projection_rows() {
        let model = tiny_model_with_ple(3, true, 1);
        let token_ids = vec![0, 1];
        let hidden = Array2::zeros((2, 4));

        let per_layer = model.compute_per_layer_inputs(&token_ids, &hidden).unwrap();
        assert_eq!(per_layer.len(), 3);
        let per_layer: Vec<_> = per_layer.into_iter().flatten().collect();

        assert_eq!(per_layer[0], per_layer[1]);
        assert_eq!(per_layer[0], per_layer[2]);
    }

    #[test]
    fn test_compute_per_layer_inputs_shared_ple_layer_inputs() {
        let model = tiny_model_with_ple(3, true, 3);
        let token_ids = vec![0, 1];
        let hidden =
            Array2::from_shape_vec((2, 4), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();

        let per_layer = model.compute_per_layer_inputs(&token_ids, &hidden).unwrap();
        assert_eq!(per_layer.len(), 3);
        let per_layer: Vec<_> = per_layer.into_iter().flatten().collect();

        assert_eq!(per_layer[0], per_layer[1]);
        assert_eq!(per_layer[0], per_layer[2]);
    }

    #[test]
    fn test_compute_per_layer_inputs_allows_truncated_projection_rows() {
        let mut model = tiny_model_with_ple(4, false, 2);
        let embed_tokens_per_layer = model
            .embed_tokens_per_layer
            .take()
            .expect("embed tokens per layer");
        model.embed_tokens_per_layer = Some(embed_tokens_per_layer.slice(s![.., 0..4]).to_owned());

        let token_ids = vec![0, 1];
        let hidden =
            Array2::from_shape_vec((2, 4), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();

        let per_layer = model.compute_per_layer_inputs(&token_ids, &hidden).unwrap();
        assert_eq!(per_layer.len(), 4);
        assert!(per_layer[0].is_some());
        assert!(per_layer[1].is_some());
        assert!(per_layer[2].is_none());
        assert!(per_layer[3].is_none());
    }
}
