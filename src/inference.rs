//! Inference engine for ternary transformer models
//!
//! Provides a high-level API for text generation with various sampling strategies:
//! - Greedy decoding (argmax)
//! - Top-k sampling
//! - Top-p (nucleus) sampling
//! - Temperature scaling
//!
//! # Example
//! ```no_run
//! use sds_quantization::inference::{InferenceEngine, SamplingConfig, GenerationConfig};
//! use sds_quantization::transformer::TernaryModel;
//!
//! // Assuming model is loaded
//! // let model = load_model(...);
//! // let engine = InferenceEngine::new(model);
//!
//! // Generate with greedy decoding
//! // let config = GenerationConfig::default()
//! //     .with_max_tokens(50)
//! //     .with_sampling(SamplingConfig::greedy());
//! // let tokens = engine.generate(&prompt_tokens, &config);
//! ```

use ndarray::Array2;
use crate::transformer::TernaryModel;

// ============================================================================
// Sampling Configuration
// ============================================================================

/// Sampling strategy for token generation
#[derive(Debug, Clone, Default)]
pub enum SamplingStrategy {
    /// Greedy decoding (argmax)
    #[default]
    Greedy,
    /// Top-k sampling
    TopK { k: usize },
    /// Top-p (nucleus) sampling
    TopP { p: f32 },
    /// Combined top-k and top-p
    TopKP { k: usize, p: f32 },
}

/// Configuration for sampling
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Sampling strategy
    pub strategy: SamplingStrategy,
    /// Temperature for softmax (1.0 = no change, <1 = sharper, >1 = flatter)
    pub temperature: f32,
    /// Random seed for reproducibility
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            strategy: SamplingStrategy::Greedy,
            temperature: 1.0,
            seed: None,
        }
    }
}

impl SamplingConfig {
    /// Create greedy sampling config
    pub fn greedy() -> Self {
        Self {
            strategy: SamplingStrategy::Greedy,
            temperature: 1.0,
            seed: None,
        }
    }

    /// Create top-k sampling config
    pub fn top_k(k: usize) -> Self {
        Self {
            strategy: SamplingStrategy::TopK { k },
            temperature: 1.0,
            seed: None,
        }
    }

    /// Create top-p (nucleus) sampling config
    pub fn top_p(p: f32) -> Self {
        Self {
            strategy: SamplingStrategy::TopP { p },
            temperature: 1.0,
            seed: None,
        }
    }

    /// Create combined top-k and top-p config
    pub fn top_kp(k: usize, p: f32) -> Self {
        Self {
            strategy: SamplingStrategy::TopKP { k, p },
            temperature: 1.0,
            seed: None,
        }
    }

    /// Set temperature
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set random seed
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

// ============================================================================
// Generation Configuration
// ============================================================================

/// Stop condition for generation
#[derive(Debug, Clone)]
pub enum StopCondition {
    /// Stop after max_tokens
    MaxTokens(usize),
    /// Stop when EOS token is generated
    EosToken(u32),
    /// Stop when any of these tokens is generated
    StopTokens(Vec<u32>),
}

/// Configuration for text generation
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of tokens to generate
    pub max_tokens: usize,
    /// Sampling configuration
    pub sampling: SamplingConfig,
    /// Stop conditions
    pub stop_conditions: Vec<StopCondition>,
    /// Whether to include prompt in output
    pub include_prompt: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 100,
            sampling: SamplingConfig::default(),
            stop_conditions: vec![StopCondition::MaxTokens(100)],
            include_prompt: true,
        }
    }
}

impl GenerationConfig {
    /// Create a new generation config
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            stop_conditions: vec![StopCondition::MaxTokens(max_tokens)],
            ..Default::default()
        }
    }

    /// Set maximum tokens
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        // Update stop condition
        self.stop_conditions
            .retain(|c| !matches!(c, StopCondition::MaxTokens(_)));
        self.stop_conditions
            .push(StopCondition::MaxTokens(max_tokens));
        self
    }

    /// Set sampling configuration
    pub fn with_sampling(mut self, sampling: SamplingConfig) -> Self {
        self.sampling = sampling;
        self
    }

    /// Add EOS token stop condition
    pub fn with_eos_token(mut self, eos_token: u32) -> Self {
        self.stop_conditions
            .push(StopCondition::EosToken(eos_token));
        self
    }

    /// Add stop tokens
    pub fn with_stop_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.stop_conditions
            .push(StopCondition::StopTokens(tokens));
        self
    }

    /// Set whether to include prompt in output
    pub fn with_include_prompt(mut self, include: bool) -> Self {
        self.include_prompt = include;
        self
    }
}

// ============================================================================
// Generation Result
// ============================================================================

/// Result of text generation
#[derive(Debug, Clone)]
pub struct GenerationResult {
    /// Generated token IDs
    pub tokens: Vec<u32>,
    /// Number of tokens generated (excluding prompt)
    pub generated_count: usize,
    /// Reason generation stopped
    pub stop_reason: StopReason,
    /// Generation statistics
    pub stats: GenerationStats,
}

/// Reason generation stopped
#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    /// Reached max tokens
    MaxTokens,
    /// Generated EOS token
    EosToken,
    /// Generated a stop token
    StopToken(u32),
    /// Exceeded context length
    ContextLength,
}

/// Statistics from generation
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    /// Total time in milliseconds
    pub total_time_ms: u64,
    /// Time per token in milliseconds
    pub time_per_token_ms: f32,
    /// Tokens per second
    pub tokens_per_second: f32,
    /// Prompt tokens
    pub prompt_tokens: usize,
    /// Generated tokens
    pub generated_tokens: usize,
}

// ============================================================================
// Random Number Generator
// ============================================================================

/// Simple xorshift64 RNG for reproducible sampling
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        // Use a non-zero seed
        Self {
            state: if seed == 0 { 0x853c49e6748fea9b } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

// ============================================================================
// Inference Engine
// ============================================================================

/// Inference engine for ternary transformer models
pub struct InferenceEngine {
    /// The underlying model
    model: TernaryModel,
    /// Current RNG state
    rng: Rng,
}

impl InferenceEngine {
    /// Create a new inference engine
    pub fn new(model: TernaryModel) -> Self {
        Self {
            model,
            rng: Rng::new(42), // Default seed
        }
    }

    /// Get reference to the underlying model
    pub fn model(&self) -> &TernaryModel {
        &self.model
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    /// Set random seed
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }

    /// Generate tokens from a prompt
    ///
    /// # Arguments
    /// * `prompt_tokens` - Input token IDs
    /// * `config` - Generation configuration
    ///
    /// # Returns
    /// Generation result with tokens and statistics
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
    ) -> GenerationResult {
        use std::time::Instant;

        // Set seed if provided
        if let Some(seed) = config.sampling.seed {
            self.set_seed(seed);
        }

        let start_time = Instant::now();
        let prompt_len = prompt_tokens.len();
        let max_seq_len = self.model.config().max_seq_len;

        // Check prompt length
        if prompt_len >= max_seq_len {
            return GenerationResult {
                tokens: prompt_tokens.to_vec(),
                generated_count: 0,
                stop_reason: StopReason::ContextLength,
                stats: GenerationStats {
                    prompt_tokens: prompt_len,
                    ..Default::default()
                },
            };
        }

        // Initialize sequence with prompt
        let mut sequence: Vec<u32> = prompt_tokens.to_vec();
        let mut generated_count = 0;
        let mut stop_reason = StopReason::MaxTokens;

        // Generate tokens one at a time
        for _ in 0..config.max_tokens {
            // Check if we've exceeded context length
            if sequence.len() >= max_seq_len {
                stop_reason = StopReason::ContextLength;
                break;
            }

            // Get next token
            let next_token = self.generate_next_token(&sequence, &config.sampling);

            // Check stop conditions
            let should_stop = config.stop_conditions.iter().any(|cond| match cond {
                StopCondition::MaxTokens(max) => generated_count >= *max,
                StopCondition::EosToken(eos) => {
                    if next_token == *eos {
                        stop_reason = StopReason::EosToken;
                        true
                    } else {
                        false
                    }
                }
                StopCondition::StopTokens(tokens) => {
                    if tokens.contains(&next_token) {
                        stop_reason = StopReason::StopToken(next_token);
                        true
                    } else {
                        false
                    }
                }
            });

            if should_stop {
                break;
            }

            sequence.push(next_token);
            generated_count += 1;
        }

        let elapsed = start_time.elapsed();
        let elapsed_ms = elapsed.as_millis() as u64;

        // Compute statistics
        let stats = GenerationStats {
            total_time_ms: elapsed_ms,
            time_per_token_ms: if generated_count > 0 {
                elapsed_ms as f32 / generated_count as f32
            } else {
                0.0
            },
            tokens_per_second: if elapsed_ms > 0 {
                (generated_count as f32 * 1000.0) / elapsed_ms as f32
            } else {
                0.0
            },
            prompt_tokens: prompt_len,
            generated_tokens: generated_count,
        };

        // Return result
        let output_tokens = if config.include_prompt {
            sequence
        } else {
            sequence[prompt_len..].to_vec()
        };

        GenerationResult {
            tokens: output_tokens,
            generated_count,
            stop_reason,
            stats,
        }
    }

    /// Generate the next token given a sequence
    fn generate_next_token(&mut self, sequence: &[u32], sampling: &SamplingConfig) -> u32 {
        // Prepare input for model
        let token_ids = vec![sequence.to_vec()];

        // Get logits for next token
        let logits = self.model.get_next_token_logits(&token_ids);

        // Extract logits for batch item 0
        let vocab_size = self.vocab_size();
        let mut token_logits = Vec::with_capacity(vocab_size);
        for v in 0..vocab_size {
            token_logits.push(logits[[0, v]]);
        }

        // Apply temperature
        if sampling.temperature != 1.0 {
            for logit in &mut token_logits {
                *logit /= sampling.temperature;
            }
        }

        // Sample based on strategy
        match &sampling.strategy {
            SamplingStrategy::Greedy => self.sample_greedy(&token_logits),
            SamplingStrategy::TopK { k } => self.sample_top_k(&token_logits, *k),
            SamplingStrategy::TopP { p } => self.sample_top_p(&token_logits, *p),
            SamplingStrategy::TopKP { k, p } => self.sample_top_kp(&token_logits, *k, *p),
        }
    }

    /// Greedy sampling (argmax)
    fn sample_greedy(&self, logits: &[f32]) -> u32 {
        let mut max_idx = 0;
        let mut max_val = f32::NEG_INFINITY;

        for (i, &logit) in logits.iter().enumerate() {
            if logit > max_val {
                max_val = logit;
                max_idx = i;
            }
        }

        max_idx as u32
    }

    /// Top-k sampling
    fn sample_top_k(&mut self, logits: &[f32], k: usize) -> u32 {
        // Get indices sorted by logit value (descending)
        let mut indices: Vec<usize> = (0..logits.len()).collect();
        indices.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());

        // Take top k
        let k = k.min(logits.len());
        let top_k_indices = &indices[..k];

        // Get logits for top k
        let top_k_logits: Vec<f32> = top_k_indices.iter().map(|&i| logits[i]).collect();

        // Convert to probabilities
        let probs = self.softmax(&top_k_logits);

        // Sample
        let sampled_idx = self.sample_from_probs(&probs);
        top_k_indices[sampled_idx] as u32
    }

    /// Top-p (nucleus) sampling
    fn sample_top_p(&mut self, logits: &[f32], p: f32) -> u32 {
        // Get indices sorted by logit value (descending)
        let mut indices: Vec<usize> = (0..logits.len()).collect();
        indices.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());

        // Convert to probabilities
        let sorted_logits: Vec<f32> = indices.iter().map(|&i| logits[i]).collect();
        let probs = self.softmax(&sorted_logits);

        // Find cutoff index where cumulative probability exceeds p
        let mut cumsum = 0.0;
        let mut cutoff_idx = probs.len();
        for (i, &prob) in probs.iter().enumerate() {
            cumsum += prob;
            if cumsum > p {
                cutoff_idx = i + 1;
                break;
            }
        }

        // Sample from truncated distribution
        let truncated_probs = &probs[..cutoff_idx];
        let truncated_indices = &indices[..cutoff_idx];

        // Renormalize
        let sum: f32 = truncated_probs.iter().sum();
        let normalized: Vec<f32> = truncated_probs.iter().map(|&p| p / sum).collect();

        let sampled_idx = self.sample_from_probs(&normalized);
        truncated_indices[sampled_idx] as u32
    }

    /// Combined top-k and top-p sampling
    fn sample_top_kp(&mut self, logits: &[f32], k: usize, p: f32) -> u32 {
        // Get indices sorted by logit value (descending)
        let mut indices: Vec<usize> = (0..logits.len()).collect();
        indices.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());

        // Take top k first
        let k = k.min(logits.len());
        let top_k_indices = &indices[..k];

        // Get logits for top k
        let top_k_logits: Vec<f32> = top_k_indices.iter().map(|&i| logits[i]).collect();

        // Convert to probabilities
        let probs = self.softmax(&top_k_logits);

        // Apply top-p within top-k
        let mut cumsum = 0.0;
        let mut cutoff_idx = probs.len();
        for (i, &prob) in probs.iter().enumerate() {
            cumsum += prob;
            if cumsum > p {
                cutoff_idx = i + 1;
                break;
            }
        }

        // Sample from truncated distribution
        let truncated_probs = &probs[..cutoff_idx];
        let truncated_indices = &top_k_indices[..cutoff_idx];

        // Renormalize
        let sum: f32 = truncated_probs.iter().sum();
        let normalized: Vec<f32> = truncated_probs.iter().map(|&p| p / sum).collect();

        let sampled_idx = self.sample_from_probs(&normalized);
        truncated_indices[sampled_idx] as u32
    }

    /// Convert logits to probabilities using softmax
    fn softmax(&self, logits: &[f32]) -> Vec<f32> {
        let max_logit = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let exp_logits: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
        let sum: f32 = exp_logits.iter().sum();

        if sum > 0.0 {
            exp_logits.iter().map(|&x| x / sum).collect()
        } else {
            vec![1.0 / logits.len() as f32; logits.len()]
        }
    }

    /// Sample an index from a probability distribution
    fn sample_from_probs(&mut self, probs: &[f32]) -> usize {
        let rand = self.rng.next_f32();
        let mut cumsum = 0.0;

        for (i, &prob) in probs.iter().enumerate() {
            cumsum += prob;
            if rand < cumsum {
                return i;
            }
        }

        // Fallback to last index
        probs.len() - 1
    }

    /// Compute logits for a batch of sequences
    ///
    /// # Arguments
    /// * `sequences` - Batch of token sequences
    ///
    /// # Returns
    /// Logits array [batch * seq_len, vocab_size]
    pub fn forward(&self, sequences: &[Vec<u32>]) -> Array2<f32> {
        self.model.forward_causal(sequences)
    }

    /// Compute perplexity on a sequence
    ///
    /// # Arguments
    /// * `tokens` - Token sequence
    ///
    /// # Returns
    /// Perplexity score (lower is better)
    pub fn compute_perplexity(&self, tokens: &[u32]) -> f32 {
        if tokens.len() < 2 {
            return f32::INFINITY;
        }

        let sequences = vec![tokens.to_vec()];
        let logits = self.model.forward_causal(&sequences);

        let vocab_size = self.vocab_size();
        let seq_len = tokens.len();

        // Compute cross-entropy loss
        let mut total_loss = 0.0;
        let mut count = 0;

        for t in 0..(seq_len - 1) {
            // Get logits for position t
            let mut pos_logits = Vec::with_capacity(vocab_size);
            for v in 0..vocab_size {
                pos_logits.push(logits[[t, v]]);
            }

            // Convert to probabilities
            let probs = self.softmax(&pos_logits);

            // Get probability of actual next token
            let target_token = tokens[t + 1] as usize;
            let prob = probs[target_token].max(1e-10); // Avoid log(0)

            total_loss += -prob.ln();
            count += 1;
        }

        if count > 0 {
            (total_loss / count as f32).exp()
        } else {
            f32::INFINITY
        }
    }
}

// ============================================================================
// Batch Inference
// ============================================================================

/// Batch generation for multiple prompts
pub struct BatchGenerator<'a> {
    engine: &'a mut InferenceEngine,
}

impl<'a> BatchGenerator<'a> {
    /// Create a new batch generator
    pub fn new(engine: &'a mut InferenceEngine) -> Self {
        Self { engine }
    }

    /// Generate for multiple prompts
    ///
    /// Note: Currently processes sequentially. Future optimization could
    /// batch the forward passes.
    pub fn generate_batch(
        &mut self,
        prompts: &[Vec<u32>],
        config: &GenerationConfig,
    ) -> Vec<GenerationResult> {
        prompts
            .iter()
            .map(|prompt| self.engine.generate(prompt, config))
            .collect()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::{TernaryBlock, TernaryModel, TernaryModelConfig};

    fn create_test_model() -> TernaryModel {
        let vocab_size = 100;
        let d_model = 64;
        let n_layers = 2;
        let n_heads = 4;
        let intermediate = 256;
        let max_seq_len = 32;

        let config = TernaryModelConfig::new(
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            intermediate,
            max_seq_len,
        )
        .with_tie_embeddings(true);

        let token_emb = ndarray::Array2::from_shape_fn((vocab_size, d_model), |(i, j)| {
            ((i + j) % 100) as f32 / 100.0 - 0.5
        });
        let pos_emb = ndarray::Array2::from_shape_fn((max_seq_len, d_model), |(i, j)| {
            ((i * 3 + j) % 100) as f32 / 100.0 - 0.5
        });

        let block_config = config.block_config();
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            let q = ndarray::Array2::from_shape_fn((d_model, d_model), |(i, j)| {
                ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
            });
            let k = ndarray::Array2::from_shape_fn((d_model, d_model), |(i, j)| {
                ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
            });
            let v = ndarray::Array2::from_shape_fn((d_model, d_model), |(i, j)| {
                ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
            });
            let o = ndarray::Array2::from_shape_fn((d_model, d_model), |(i, j)| {
                ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
            });
            let up = ndarray::Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
                ((i * 31 + j * 3) % 100) as f32 / 100.0 - 0.5
            });
            let down = ndarray::Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
                ((i * 37 + j * 2) % 100) as f32 / 100.0 - 0.5
            });

            blocks.push(TernaryBlock::standard(
                q,
                k,
                v,
                o,
                up,
                down,
                None,
                None,
                None,
                None,
                block_config.clone(),
            ));
        }

        TernaryModel::new(token_emb, pos_emb, blocks, None, None, None, config)
    }

    #[test]
    fn test_sampling_config() {
        let config = SamplingConfig::greedy();
        assert!(matches!(config.strategy, SamplingStrategy::Greedy));

        let config = SamplingConfig::top_k(50).with_temperature(0.8);
        assert!(matches!(config.strategy, SamplingStrategy::TopK { k: 50 }));
        assert!((config.temperature - 0.8).abs() < 1e-6);

        let config = SamplingConfig::top_p(0.95);
        assert!(matches!(config.strategy, SamplingStrategy::TopP { p } if (p - 0.95).abs() < 1e-6));
    }

    #[test]
    fn test_generation_config() {
        let config = GenerationConfig::new(50)
            .with_sampling(SamplingConfig::top_k(40))
            .with_eos_token(2)
            .with_include_prompt(false);

        assert_eq!(config.max_tokens, 50);
        assert!(!config.include_prompt);
    }

    #[test]
    fn test_rng_reproducibility() {
        let mut rng1 = Rng::new(12345);
        let mut rng2 = Rng::new(12345);

        for _ in 0..100 {
            assert_eq!(rng1.next_u64(), rng2.next_u64());
        }
    }

    #[test]
    fn test_rng_different_seeds() {
        let mut rng1 = Rng::new(12345);
        let mut rng2 = Rng::new(54321);

        let mut same = true;
        for _ in 0..10 {
            if rng1.next_u64() != rng2.next_u64() {
                same = false;
                break;
            }
        }
        assert!(!same);
    }

    #[test]
    fn test_engine_creation() {
        let model = create_test_model();
        let engine = InferenceEngine::new(model);

        assert_eq!(engine.vocab_size(), 100);
    }

    #[test]
    fn test_greedy_generation() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        let prompt = vec![1u32, 2, 3];
        let config = GenerationConfig::new(5).with_sampling(SamplingConfig::greedy());

        let result = engine.generate(&prompt, &config);

        assert!(result.tokens.len() >= prompt.len());
        assert!(result.generated_count <= 5);
    }

    #[test]
    fn test_top_k_generation() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        let prompt = vec![1u32, 2, 3];
        let config = GenerationConfig::new(5)
            .with_sampling(SamplingConfig::top_k(10).with_seed(42));

        let result = engine.generate(&prompt, &config);

        assert!(result.tokens.len() >= prompt.len());
    }

    #[test]
    fn test_reproducibility_with_seed() {
        let model1 = create_test_model();
        let model2 = create_test_model();

        let mut engine1 = InferenceEngine::new(model1);
        let mut engine2 = InferenceEngine::new(model2);

        let prompt = vec![1u32, 2, 3];
        let config = GenerationConfig::new(10)
            .with_sampling(SamplingConfig::top_k(10).with_seed(12345));

        let result1 = engine1.generate(&prompt, &config);
        let result2 = engine2.generate(&prompt, &config);

        assert_eq!(result1.tokens, result2.tokens);
    }

    #[test]
    fn test_eos_stopping() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        let prompt = vec![1u32, 2, 3];
        // EOS token unlikely to be generated quickly with random weights
        // With max_seq_len=32 and prompt=3, we can generate at most 29 tokens
        let config = GenerationConfig::new(20)
            .with_sampling(SamplingConfig::greedy())
            .with_eos_token(99);

        let result = engine.generate(&prompt, &config);

        // Should either stop at EOS, max tokens, or context length
        assert!(
            result.stop_reason == StopReason::MaxTokens
                || result.stop_reason == StopReason::EosToken
                || result.stop_reason == StopReason::ContextLength
        );
    }

    #[test]
    fn test_context_length_limit() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        // Prompt exceeds max_seq_len (32)
        let prompt: Vec<u32> = (0..40).map(|i| i as u32).collect();
        let config = GenerationConfig::new(10);

        let result = engine.generate(&prompt, &config);

        assert_eq!(result.stop_reason, StopReason::ContextLength);
        assert_eq!(result.generated_count, 0);
    }

    #[test]
    fn test_generation_stats() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        let prompt = vec![1u32, 2, 3];
        let config = GenerationConfig::new(5);

        let result = engine.generate(&prompt, &config);

        assert_eq!(result.stats.prompt_tokens, 3);
        assert!(result.stats.generated_tokens <= 5);
    }

    #[test]
    fn test_exclude_prompt() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);

        let prompt = vec![1u32, 2, 3];
        let config = GenerationConfig::new(5)
            .with_sampling(SamplingConfig::greedy())
            .with_include_prompt(false);

        let result = engine.generate(&prompt, &config);

        // Output should not include prompt
        assert!(result.tokens.len() <= 5);
        assert_eq!(result.generated_count, result.tokens.len());
    }

    #[test]
    fn test_perplexity_computation() {
        let model = create_test_model();
        let engine = InferenceEngine::new(model);

        let tokens = vec![1u32, 2, 3, 4, 5];
        let perplexity = engine.compute_perplexity(&tokens);

        assert!(perplexity.is_finite());
        assert!(perplexity > 0.0);
    }

    #[test]
    fn test_batch_generation() {
        let model = create_test_model();
        let mut engine = InferenceEngine::new(model);
        let mut batch_gen = BatchGenerator::new(&mut engine);

        let prompts = vec![vec![1u32, 2], vec![3u32, 4, 5]];
        let config = GenerationConfig::new(3);

        let results = batch_gen.generate_batch(&prompts, &config);

        assert_eq!(results.len(), 2);
    }
}
