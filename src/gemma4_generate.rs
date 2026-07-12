//! Gemma 4 text generation implementation
//!
//! This module provides a simple implementation of text generation for Gemma-style models,
//! including configuration, sampling, and a minimal model implementation for testing.

use std::path::Path;

use ndarray::{Array1, Array2, Axis};
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::gemma4::{Gemma4Block, Gemma4Loader, Gemma4TextConfig};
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

/// Complete Gemma 4 text model assembled from real loaded transformer blocks.
pub struct Gemma4Model {
    embed_tokens: Array2<f32>,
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
        let embed_tokens = loader.load_embed_tokens()?;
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
            blocks,
            final_norm_weight,
            config,
            logit_softcap: None,
        })
    }

    /// Construct from in-memory parts, primarily for deterministic tests.
    pub fn from_parts(
        embed_tokens: Array2<f32>,
        blocks: Vec<Gemma4Block>,
        final_norm_weight: Array1<f32>,
        config: Gemma4TextConfig,
    ) -> Result<Self, String> {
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
            blocks,
            final_norm_weight,
            config,
            logit_softcap: None,
        })
    }

    pub fn with_logit_softcap(mut self, softcap: Option<f32>) -> Self {
        self.logit_softcap = softcap;
        self
    }

    pub fn config(&self) -> &Gemma4TextConfig {
        &self.config
    }

    /// Run embedding, every real transformer block, final norm, and tied LM head.
    pub fn forward(&self, token_ids: &[u32]) -> Result<Array2<f32>, String> {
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
        for block in &self.blocks {
            hidden = block.forward(&hidden);
        }
        hidden = rms_norm(&hidden, &self.final_norm_weight, self.config.rms_norm_eps);
        let mut logits = hidden.dot(&self.embed_tokens.t());
        if let Some(cap) = self.logit_softcap {
            logits.mapv_inplace(|value| cap * (value / cap).tanh());
        }
        Ok(logits)
    }

    /// Autoregressive generation using greedy or seeded temperature/top-k sampling.
    pub fn generate(&self, input_ids: &[u32], cfg: &GenerationConfig) -> Result<Vec<u32>, String> {
        if input_ids.is_empty() {
            return Err("input_ids must not be empty".to_string());
        }
        let mut tokens = input_ids.to_vec();
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        for _ in 0..cfg.max_new_tokens {
            let logits = self.forward(&tokens)?;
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
