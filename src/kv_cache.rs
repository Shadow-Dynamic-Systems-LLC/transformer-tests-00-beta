//! KV-Cache for Autoregressive Decoding
//!
//! This module implements the KV-cache with scale retention for quantized
//! attention in autoregressive decoding, per SDS-ATTN specification.
//!
//! Key features:
//! - Preallocated storage for K and V tensors
//! - Per-time-step scale tracking (critical for quantized attention)
//! - Support for incremental append operations
//! - Batch selection for beam search

use ndarray::{Array4, s};
use std::fmt;

use crate::attention::{QuantizedTensor, QuantizationMode, ScaleInfo};

// ============================================================================
// Configuration
// ============================================================================

/// Configuration for KV-cache
#[derive(Debug, Clone)]
pub struct KVCacheConfig {
    /// Batch size
    pub batch_size: usize,
    /// Number of attention heads
    pub n_heads: usize,
    /// Dimension per head
    pub d_head: usize,
    /// Maximum sequence length the cache can hold
    pub max_seq_len: usize,
    /// Bit-width for K quantization
    pub bits_k: u8,
    /// Bit-width for V quantization
    pub bits_v: u8,
    /// Quantization mode for K
    pub k_mode: QuantizationMode,
    /// Quantization mode for V
    pub v_mode: QuantizationMode,
}

impl KVCacheConfig {
    /// Create a new cache configuration
    pub fn new(
        batch_size: usize,
        n_heads: usize,
        d_head: usize,
        max_seq_len: usize,
        bits: u8,
    ) -> Self {
        Self {
            batch_size,
            n_heads,
            d_head,
            max_seq_len,
            bits_k: bits,
            bits_v: bits,
            k_mode: QuantizationMode::PerHead,
            v_mode: QuantizationMode::PerHead,
        }
    }

    /// Set different bit-widths for K and V
    pub fn with_bits(mut self, bits_k: u8, bits_v: u8) -> Self {
        self.bits_k = bits_k;
        self.bits_v = bits_v;
        self
    }

    /// Set quantization modes
    pub fn with_modes(mut self, k_mode: QuantizationMode, v_mode: QuantizationMode) -> Self {
        self.k_mode = k_mode;
        self.v_mode = v_mode;
        self
    }
}

// ============================================================================
// Errors
// ============================================================================

/// Errors that can occur during cache operations
#[derive(Debug)]
pub enum CacheError {
    /// Cache is full and cannot accept more tokens
    CacheFull { max_len: usize, current_len: usize },
    /// Batch size mismatch between cache and input
    BatchSizeMismatch { expected: usize, got: usize },
    /// Shape mismatch between expected and actual tensor shapes
    ShapeMismatch { expected: String, got: String },
    /// Invalid position for operation
    InvalidPosition { position: usize, max: usize },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::CacheFull { max_len, current_len } => {
                write!(f, "Cache is full: max_len={}, current_len={}", max_len, current_len)
            }
            CacheError::BatchSizeMismatch { expected, got } => {
                write!(f, "Batch size mismatch: expected {}, got {}", expected, got)
            }
            CacheError::ShapeMismatch { expected, got } => {
                write!(f, "Shape mismatch: expected {}, got {}", expected, got)
            }
            CacheError::InvalidPosition { position, max } => {
                write!(f, "Invalid position {}, max is {}", position, max)
            }
        }
    }
}

impl std::error::Error for CacheError {}

// ============================================================================
// KV-Cache
// ============================================================================

/// KV-Cache for autoregressive attention decoding
///
/// Stores quantized K and V tensors with their associated scales,
/// enabling efficient incremental attention computation.
///
/// # Scale Retention (Critical)
///
/// For quantized attention, scales MUST be retained per time step.
/// This is because:
/// - Q @ K^T requires: score = Q_int @ K_int^T * s_Q * s_K * softmax_scale
/// - Each cached K token may have a different scale
/// - Using wrong scales causes attention distribution corruption
///
/// # Memory Layout
///
/// ```text
/// k_cache: [batch, n_heads, max_seq_len, d_head]
/// v_cache: [batch, n_heads, max_seq_len, d_head]
/// k_scales: Vec<ScaleInfo> with one entry per time step
/// v_scales: Vec<ScaleInfo> with one entry per time step
/// ```
pub struct KVCache {
    /// Cached K values (quantized integers)
    k_cache: Array4<i32>,
    /// Cached V values (quantized integers)
    v_cache: Array4<i32>,
    /// Scales for each cached K token
    k_scales: Vec<ScaleInfo>,
    /// Scales for each cached V token
    v_scales: Vec<ScaleInfo>,
    /// Current position in the cache (number of tokens stored)
    current_pos: usize,
    /// Configuration
    config: KVCacheConfig,
}

impl KVCache {
    /// Create a new empty KV-cache with preallocated storage
    ///
    /// # Arguments
    /// * `config` - Cache configuration
    ///
    /// # Returns
    /// Empty cache ready for use
    pub fn new(config: KVCacheConfig) -> Self {
        let k_cache = Array4::<i32>::zeros((
            config.batch_size,
            config.n_heads,
            config.max_seq_len,
            config.d_head,
        ));
        let v_cache = Array4::<i32>::zeros((
            config.batch_size,
            config.n_heads,
            config.max_seq_len,
            config.d_head,
        ));

        Self {
            k_cache,
            v_cache,
            k_scales: Vec::with_capacity(config.max_seq_len),
            v_scales: Vec::with_capacity(config.max_seq_len),
            current_pos: 0,
            config,
        }
    }

    /// Initialize cache from prefill output
    ///
    /// Use this after the initial prefill pass to populate the cache
    /// with the full context's K and V values.
    ///
    /// # Arguments
    /// * `k` - Quantized K tensor from prefill [batch, n_heads, seq_len, d_head]
    /// * `v` - Quantized V tensor from prefill [batch, n_heads, seq_len, d_head]
    /// * `config` - Cache configuration
    ///
    /// # Returns
    /// Initialized cache with prefill data
    pub fn from_prefill(
        k: &QuantizedTensor,
        v: &QuantizedTensor,
        config: KVCacheConfig,
    ) -> Result<Self, CacheError> {
        let (batch, n_heads, seq_len, d_head) = k.values.dim();

        // Validate dimensions
        if batch != config.batch_size {
            return Err(CacheError::BatchSizeMismatch {
                expected: config.batch_size,
                got: batch,
            });
        }

        if seq_len > config.max_seq_len {
            return Err(CacheError::CacheFull {
                max_len: config.max_seq_len,
                current_len: seq_len,
            });
        }

        let expected_shape = format!("[{}, {}, *, {}]", config.batch_size, config.n_heads, config.d_head);
        if n_heads != config.n_heads || d_head != config.d_head {
            return Err(CacheError::ShapeMismatch {
                expected: expected_shape,
                got: format!("[{}, {}, {}, {}]", batch, n_heads, seq_len, d_head),
            });
        }

        // Create cache with preallocated storage
        let mut cache = Self::new(config);

        // Copy K values to cache
        for b in 0..batch {
            for h in 0..n_heads {
                for t in 0..seq_len {
                    for d in 0..d_head {
                        cache.k_cache[[b, h, t, d]] = k.values[[b, h, t, d]];
                        cache.v_cache[[b, h, t, d]] = v.values[[b, h, t, d]];
                    }
                }
            }
        }

        // Store scales per time step
        // For the initial prefill, we need to extract per-token scales
        // from the potentially coarser scale representation
        for t in 0..seq_len {
            cache.k_scales.push(extract_scale_for_position(&k.scales, t));
            cache.v_scales.push(extract_scale_for_position(&v.scales, t));
        }

        cache.current_pos = seq_len;

        Ok(cache)
    }

    /// Append new K and V tokens to the cache
    ///
    /// Used during autoregressive decoding to add the current token's
    /// K and V values.
    ///
    /// # Arguments
    /// * `k` - Quantized K for new token(s) [batch, n_heads, num_new, d_head]
    /// * `v` - Quantized V for new token(s) [batch, n_heads, num_new, d_head]
    ///
    /// # Returns
    /// Ok(()) on success, CacheError if cache is full or dimensions mismatch
    pub fn append(
        &mut self,
        k: &QuantizedTensor,
        v: &QuantizedTensor,
    ) -> Result<(), CacheError> {
        let (batch, n_heads, num_new, d_head) = k.values.dim();

        // Validate batch size
        if batch != self.config.batch_size {
            return Err(CacheError::BatchSizeMismatch {
                expected: self.config.batch_size,
                got: batch,
            });
        }

        // Check capacity
        if self.current_pos + num_new > self.config.max_seq_len {
            return Err(CacheError::CacheFull {
                max_len: self.config.max_seq_len,
                current_len: self.current_pos + num_new,
            });
        }

        // Validate shape
        if n_heads != self.config.n_heads || d_head != self.config.d_head {
            return Err(CacheError::ShapeMismatch {
                expected: format!("[{}, {}, *, {}]",
                    self.config.batch_size, self.config.n_heads, self.config.d_head),
                got: format!("[{}, {}, {}, {}]", batch, n_heads, num_new, d_head),
            });
        }

        // Copy new values to cache
        for b in 0..batch {
            for h in 0..n_heads {
                for t in 0..num_new {
                    let cache_pos = self.current_pos + t;
                    for d in 0..d_head {
                        self.k_cache[[b, h, cache_pos, d]] = k.values[[b, h, t, d]];
                        self.v_cache[[b, h, cache_pos, d]] = v.values[[b, h, t, d]];
                    }
                }
            }
        }

        // Store scales for each new position
        for t in 0..num_new {
            self.k_scales.push(extract_scale_for_position(&k.scales, t));
            self.v_scales.push(extract_scale_for_position(&v.scales, t));
        }

        self.current_pos += num_new;

        Ok(())
    }

    /// Get cached K values up to current position
    ///
    /// # Returns
    /// Tuple of (K values view, K scales slice)
    pub fn get_k(&self) -> (Array4<i32>, &[ScaleInfo]) {
        let view = self.k_cache.slice(s![.., .., 0..self.current_pos, ..]);
        (view.to_owned(), &self.k_scales[..])
    }

    /// Get cached V values up to current position
    ///
    /// # Returns
    /// Tuple of (V values view, V scales slice)
    pub fn get_v(&self) -> (Array4<i32>, &[ScaleInfo]) {
        let view = self.v_cache.slice(s![.., .., 0..self.current_pos, ..]);
        (view.to_owned(), &self.v_scales[..])
    }

    /// Get K values as a QuantizedTensor
    ///
    /// Combines the cached values with a composite scale for the full sequence.
    pub fn get_k_tensor(&self) -> QuantizedTensor {
        let (values, scales) = self.get_k();
        let composite_scale = combine_scales_for_sequence(scales);
        QuantizedTensor::new(values, composite_scale, self.config.bits_k)
    }

    /// Get V values as a QuantizedTensor
    pub fn get_v_tensor(&self) -> QuantizedTensor {
        let (values, scales) = self.get_v();
        let composite_scale = combine_scales_for_sequence(scales);
        QuantizedTensor::new(values, composite_scale, self.config.bits_v)
    }

    /// Current number of cached tokens
    pub fn current_length(&self) -> usize {
        self.current_pos
    }

    /// Remaining capacity in the cache
    pub fn remaining_capacity(&self) -> usize {
        self.config.max_seq_len - self.current_pos
    }

    /// Maximum sequence length the cache can hold
    pub fn max_length(&self) -> usize {
        self.config.max_seq_len
    }

    /// Check if cache is full
    pub fn is_full(&self) -> bool {
        self.current_pos >= self.config.max_seq_len
    }

    /// Reset the cache to empty state
    ///
    /// Clears all stored K/V values and scales without deallocating.
    pub fn reset(&mut self) {
        self.k_cache.fill(0);
        self.v_cache.fill(0);
        self.k_scales.clear();
        self.v_scales.clear();
        self.current_pos = 0;
    }

    /// Select specific batch indices (for beam search)
    ///
    /// Creates a new cache containing only the specified batch indices.
    /// This is useful for beam search where beams are reordered.
    ///
    /// # Arguments
    /// * `indices` - Batch indices to select
    ///
    /// # Returns
    /// New cache with selected batches
    pub fn select_batch(&self, indices: &[usize]) -> Result<Self, CacheError> {
        let new_batch_size = indices.len();

        // Validate indices
        for &idx in indices {
            if idx >= self.config.batch_size {
                return Err(CacheError::InvalidPosition {
                    position: idx,
                    max: self.config.batch_size - 1,
                });
            }
        }

        let mut new_config = self.config.clone();
        new_config.batch_size = new_batch_size;

        let mut new_cache = Self::new(new_config);

        // Copy selected batches
        for (new_b, &old_b) in indices.iter().enumerate() {
            for h in 0..self.config.n_heads {
                for t in 0..self.current_pos {
                    for d in 0..self.config.d_head {
                        new_cache.k_cache[[new_b, h, t, d]] = self.k_cache[[old_b, h, t, d]];
                        new_cache.v_cache[[new_b, h, t, d]] = self.v_cache[[old_b, h, t, d]];
                    }
                }
            }
        }

        // Copy scales (scales are per-position, not per-batch)
        new_cache.k_scales = self.k_scales.clone();
        new_cache.v_scales = self.v_scales.clone();
        new_cache.current_pos = self.current_pos;

        Ok(new_cache)
    }

    /// Get cache configuration
    pub fn config(&self) -> &KVCacheConfig {
        &self.config
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Extract scale for a specific position from a ScaleInfo
///
/// Handles different scale granularities (global, per-head, per-token, etc.)
fn extract_scale_for_position(scales: &ScaleInfo, position: usize) -> ScaleInfo {
    match scales {
        ScaleInfo::Global(s) => ScaleInfo::Global(*s),
        ScaleInfo::PerHead(s) => ScaleInfo::PerHead(s.clone()),
        ScaleInfo::PerToken(s) => {
            // Extract single token's scale
            if position < s.len() {
                ScaleInfo::Global(s[position])
            } else {
                // Fallback: use last scale if position exceeds
                ScaleInfo::Global(s[s.len() - 1])
            }
        }
        ScaleInfo::PerHeadPerToken(s) => {
            // Extract column for this position
            if position < s.ncols() {
                let n_heads = s.nrows();
                let mut head_scales = ndarray::Array1::<f32>::zeros(n_heads);
                for h in 0..n_heads {
                    head_scales[h] = s[[h, position]];
                }
                ScaleInfo::PerHead(head_scales)
            } else {
                // Fallback: use last column
                let n_heads = s.nrows();
                let last_col = s.ncols() - 1;
                let mut head_scales = ndarray::Array1::<f32>::zeros(n_heads);
                for h in 0..n_heads {
                    head_scales[h] = s[[h, last_col]];
                }
                ScaleInfo::PerHead(head_scales)
            }
        }
    }
}

/// Combine per-position scales into a sequence-level scale
///
/// Each cache entry holds the scale a single token was quantized with, so
/// the combined representation MUST preserve one scale per position —
/// collapsing to a max would dequantize every other token with the wrong
/// scale and corrupt the attention distribution (see the scale-retention
/// note on [`KVCache`]).
///
/// Entries are `Global` or `PerHead` (that's what
/// `extract_scale_for_position` produces); mixed sequences degrade
/// gracefully by taking each position's max across heads.
fn combine_scales_for_sequence(scales: &[ScaleInfo]) -> ScaleInfo {
    if scales.is_empty() {
        return ScaleInfo::Global(1.0);
    }

    let seq_len = scales.len();
    let all_global = scales.iter().all(|s| matches!(s, ScaleInfo::Global(_)));
    let all_per_head = scales.iter().all(|s| matches!(s, ScaleInfo::PerHead(_)));

    if all_global {
        // One scale per position → PerToken, indexed by cache position
        let mut token_scales = ndarray::Array1::<f32>::zeros(seq_len);
        for (t, scale) in scales.iter().enumerate() {
            if let ScaleInfo::Global(s) = scale {
                token_scales[t] = *s;
            }
        }
        ScaleInfo::PerToken(token_scales)
    } else if all_per_head {
        // One scale per (head, position) → PerHeadPerToken
        let n_heads = match &scales[0] {
            ScaleInfo::PerHead(s) => s.len(),
            _ => unreachable!(),
        };
        let mut combined = ndarray::Array2::<f32>::zeros((n_heads, seq_len));
        for (t, scale) in scales.iter().enumerate() {
            if let ScaleInfo::PerHead(s) = scale {
                for h in 0..n_heads {
                    combined[[h, t]] = s[h];
                }
            }
        }
        ScaleInfo::PerHeadPerToken(combined)
    } else {
        // Mixed granularities: preserve per-position scales, collapsing
        // heads with a max where necessary
        let mut token_scales = ndarray::Array1::<f32>::zeros(seq_len);
        for (t, scale) in scales.iter().enumerate() {
            token_scales[t] = match scale {
                ScaleInfo::Global(s) => *s,
                ScaleInfo::PerHead(s) => s.iter().fold(0.0f32, |a, &b| a.max(b)),
                ScaleInfo::PerToken(s) => s.iter().fold(0.0f32, |a, &b| a.max(b)),
                ScaleInfo::PerHeadPerToken(s) => s.iter().fold(0.0f32, |a, &b| a.max(b)),
            };
        }
        ScaleInfo::PerToken(token_scales)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn create_test_config() -> KVCacheConfig {
        KVCacheConfig::new(
            2,   // batch_size
            4,   // n_heads
            32,  // d_head
            128, // max_seq_len
            8,   // bits
        )
    }

    #[test]
    fn test_kv_cache_config_new() {
        let config = KVCacheConfig::new(2, 4, 32, 128, 8);
        assert_eq!(config.batch_size, 2);
        assert_eq!(config.n_heads, 4);
        assert_eq!(config.d_head, 32);
        assert_eq!(config.max_seq_len, 128);
        assert_eq!(config.bits_k, 8);
        assert_eq!(config.bits_v, 8);
    }

    #[test]
    fn test_kv_cache_config_builders() {
        let config = KVCacheConfig::new(2, 4, 32, 128, 8)
            .with_bits(4, 8)
            .with_modes(QuantizationMode::PerToken, QuantizationMode::Global);

        assert_eq!(config.bits_k, 4);
        assert_eq!(config.bits_v, 8);
        assert!(matches!(config.k_mode, QuantizationMode::PerToken));
        assert!(matches!(config.v_mode, QuantizationMode::Global));
    }

    #[test]
    fn test_kv_cache_new() {
        let config = create_test_config();
        let cache = KVCache::new(config);

        assert_eq!(cache.current_length(), 0);
        assert_eq!(cache.remaining_capacity(), 128);
        assert!(!cache.is_full());
    }

    #[test]
    fn test_kv_cache_from_prefill() {
        let config = create_test_config();
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let seq_len = 10;
        let d_head = config.d_head;

        // Create test K and V tensors
        let k_values = Array4::<i32>::from_shape_fn(
            (batch, n_heads, seq_len, d_head),
            |(b, h, t, d)| (b * 1000 + h * 100 + t * 10 + d) as i32,
        );
        let v_values = Array4::<i32>::from_shape_fn(
            (batch, n_heads, seq_len, d_head),
            |(b, h, t, d)| (b * 1000 + h * 100 + t * 10 + d + 1) as i32,
        );

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        let cache = KVCache::from_prefill(&k, &v, config).unwrap();

        assert_eq!(cache.current_length(), seq_len);
        assert_eq!(cache.remaining_capacity(), 128 - seq_len);
    }

    #[test]
    fn test_kv_cache_append() {
        let config = create_test_config();
        let mut cache = KVCache::new(config.clone());

        // Append a single token
        let k_values = Array4::<i32>::ones((config.batch_size, config.n_heads, 1, config.d_head));
        let v_values = Array4::<i32>::ones((config.batch_size, config.n_heads, 1, config.d_head)) * 2;

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        cache.append(&k, &v).unwrap();
        assert_eq!(cache.current_length(), 1);

        // Append another token
        cache.append(&k, &v).unwrap();
        assert_eq!(cache.current_length(), 2);
    }

    #[test]
    fn test_kv_cache_append_multiple() {
        let config = create_test_config();
        let mut cache = KVCache::new(config.clone());

        // Append 5 tokens at once
        let k_values = Array4::<i32>::ones((config.batch_size, config.n_heads, 5, config.d_head));
        let v_values = Array4::<i32>::ones((config.batch_size, config.n_heads, 5, config.d_head));

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        cache.append(&k, &v).unwrap();
        assert_eq!(cache.current_length(), 5);
    }

    #[test]
    fn test_kv_cache_get_k_v() {
        let config = create_test_config();
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let seq_len = 5;
        let d_head = config.d_head;

        let k_values = Array4::<i32>::from_shape_fn(
            (batch, n_heads, seq_len, d_head),
            |(_, _, t, _)| t as i32,
        );
        let v_values = Array4::<i32>::from_shape_fn(
            (batch, n_heads, seq_len, d_head),
            |(_, _, t, _)| (t * 2) as i32,
        );

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        let cache = KVCache::from_prefill(&k, &v, config).unwrap();

        let (k_cached, k_scales) = cache.get_k();
        let (v_cached, v_scales) = cache.get_v();

        assert_eq!(k_cached.shape(), &[batch, n_heads, seq_len, d_head]);
        assert_eq!(v_cached.shape(), &[batch, n_heads, seq_len, d_head]);
        assert_eq!(k_scales.len(), seq_len);
        assert_eq!(v_scales.len(), seq_len);

        // Verify values
        assert_eq!(k_cached[[0, 0, 2, 0]], 2);
        assert_eq!(v_cached[[0, 0, 2, 0]], 4);
    }

    #[test]
    fn test_kv_cache_reset() {
        let config = create_test_config();
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let d_head = config.d_head;

        let k_values = Array4::<i32>::ones((batch, n_heads, 5, d_head));
        let v_values = Array4::<i32>::ones((batch, n_heads, 5, d_head));

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        let mut cache = KVCache::from_prefill(&k, &v, config).unwrap();
        assert_eq!(cache.current_length(), 5);

        cache.reset();
        assert_eq!(cache.current_length(), 0);
        assert_eq!(cache.remaining_capacity(), 128);
    }

    #[test]
    fn test_kv_cache_full_error() {
        let config = KVCacheConfig::new(1, 1, 8, 4, 8); // Small max_seq_len
        let mut cache = KVCache::new(config.clone());

        let k = QuantizedTensor::new(
            Array4::<i32>::zeros((1, 1, 3, 8)),
            ScaleInfo::Global(0.1),
            8,
        );
        let v = k.clone();

        // First append: 3 tokens
        cache.append(&k, &v).unwrap();

        // Second append: would exceed max_seq_len (3 + 3 = 6 > 4)
        let result = cache.append(&k, &v);
        assert!(matches!(result, Err(CacheError::CacheFull { .. })));
    }

    #[test]
    fn test_kv_cache_batch_mismatch_error() {
        let config = KVCacheConfig::new(2, 4, 32, 128, 8);
        let mut cache = KVCache::new(config);

        // Wrong batch size
        let k = QuantizedTensor::new(
            Array4::<i32>::zeros((3, 4, 1, 32)), // batch=3, but config expects 2
            ScaleInfo::Global(0.1),
            8,
        );
        let v = k.clone();

        let result = cache.append(&k, &v);
        assert!(matches!(result, Err(CacheError::BatchSizeMismatch { .. })));
    }

    #[test]
    fn test_kv_cache_select_batch() {
        let config = KVCacheConfig::new(4, 2, 16, 64, 8);
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let seq_len = 5;
        let d_head = config.d_head;

        // Create cache with batch-specific values
        let k_values = Array4::<i32>::from_shape_fn(
            (batch, n_heads, seq_len, d_head),
            |(b, _, _, _)| (b * 100) as i32, // Each batch has unique values
        );
        let v_values = k_values.clone();

        let k = QuantizedTensor::new(k_values, ScaleInfo::Global(0.1), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::Global(0.1), 8);

        let cache = KVCache::from_prefill(&k, &v, config).unwrap();

        // Select batches 1 and 3
        let selected = cache.select_batch(&[1, 3]).unwrap();

        assert_eq!(selected.config().batch_size, 2);
        assert_eq!(selected.current_length(), seq_len);

        // Verify values are from correct original batches
        let (k_selected, _) = selected.get_k();
        assert_eq!(k_selected[[0, 0, 0, 0]], 100); // Original batch 1
        assert_eq!(k_selected[[1, 0, 0, 0]], 300); // Original batch 3
    }

    #[test]
    fn test_kv_cache_with_per_head_scales() {
        let config = create_test_config();
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let seq_len = 5;
        let d_head = config.d_head;

        let k_values = Array4::<i32>::ones((batch, n_heads, seq_len, d_head));
        let v_values = Array4::<i32>::ones((batch, n_heads, seq_len, d_head));

        // Use per-head scales
        let per_head_scales = Array1::from_vec(vec![0.1, 0.2, 0.3, 0.4]);
        let k = QuantizedTensor::new(k_values, ScaleInfo::PerHead(per_head_scales.clone()), 8);
        let v = QuantizedTensor::new(v_values, ScaleInfo::PerHead(per_head_scales), 8);

        let cache = KVCache::from_prefill(&k, &v, config).unwrap();

        // Scales should be stored per position
        let (_, k_scales) = cache.get_k();
        assert_eq!(k_scales.len(), seq_len);
    }

    #[test]
    fn test_extract_scale_for_position() {
        // Test Global scale
        let global = ScaleInfo::Global(0.5);
        let extracted = extract_scale_for_position(&global, 0);
        assert!(matches!(extracted, ScaleInfo::Global(s) if (s - 0.5).abs() < 1e-6));

        // Test PerHead scale
        let per_head = ScaleInfo::PerHead(Array1::from_vec(vec![0.1, 0.2, 0.3]));
        let extracted = extract_scale_for_position(&per_head, 5);
        if let ScaleInfo::PerHead(s) = extracted {
            assert_eq!(s.len(), 3);
            assert!((s[1] - 0.2).abs() < 1e-6);
        } else {
            panic!("Expected PerHead");
        }

        // Test PerToken scale
        let per_token = ScaleInfo::PerToken(Array1::from_vec(vec![0.1, 0.2, 0.3, 0.4]));
        let extracted = extract_scale_for_position(&per_token, 2);
        assert!(matches!(extracted, ScaleInfo::Global(s) if (s - 0.3).abs() < 1e-6));
    }

    #[test]
    fn test_combine_scales_for_sequence() {
        // Global per-position scales must be preserved per token, not
        // collapsed to a max (regression: max-collapsing dequantized every
        // non-max token with the wrong scale)
        let scales = vec![
            ScaleInfo::Global(0.1),
            ScaleInfo::Global(0.2),
            ScaleInfo::Global(0.15),
        ];
        let combined = combine_scales_for_sequence(&scales);
        if let ScaleInfo::PerToken(s) = combined {
            assert_eq!(s.len(), 3);
            assert!((s[0] - 0.1).abs() < 1e-6);
            assert!((s[1] - 0.2).abs() < 1e-6);
            assert!((s[2] - 0.15).abs() < 1e-6);
        } else {
            panic!("Expected PerToken");
        }

        // PerHead per-position scales must be preserved per (head, token)
        let scales = vec![
            ScaleInfo::PerHead(Array1::from_vec(vec![0.1, 0.2])),
            ScaleInfo::PerHead(Array1::from_vec(vec![0.15, 0.1])),
        ];
        let combined = combine_scales_for_sequence(&scales);
        if let ScaleInfo::PerHeadPerToken(s) = combined {
            assert_eq!(s.dim(), (2, 2));
            assert!((s[[0, 0]] - 0.1).abs() < 1e-6);
            assert!((s[[1, 0]] - 0.2).abs() < 1e-6);
            assert!((s[[0, 1]] - 0.15).abs() < 1e-6);
            assert!((s[[1, 1]] - 0.1).abs() < 1e-6);
        } else {
            panic!("Expected PerHeadPerToken");
        }
    }

    #[test]
    fn test_cached_dequantization_uses_per_token_scales() {
        // End-to-end: two tokens quantized with very different scales must
        // each dequantize with their own scale via get_k_tensor()
        let config = KVCacheConfig::new(1, 1, 2, 8, 8);
        let mut cache = KVCache::new(config);

        // Token 0: values [100, 100] at scale 0.01 → 1.0
        let k0 = QuantizedTensor::new(
            Array4::<i32>::from_elem((1, 1, 1, 2), 100),
            ScaleInfo::Global(0.01),
            8,
        );
        // Token 1: values [10, 10] at scale 1.0 → 10.0
        let k1 = QuantizedTensor::new(
            Array4::<i32>::from_elem((1, 1, 1, 2), 10),
            ScaleInfo::Global(1.0),
            8,
        );
        cache.append(&k0, &k0).unwrap();
        cache.append(&k1, &k1).unwrap();

        let k = cache.get_k_tensor();
        let deq = k.dequantize();
        assert!((deq[[0, 0, 0, 0]] - 1.0).abs() < 1e-6, "token 0 scale wrong");
        assert!((deq[[0, 0, 1, 0]] - 10.0).abs() < 1e-6, "token 1 scale wrong");
    }

    #[test]
    fn test_kv_cache_incremental_decode_simulation() {
        // Simulate a typical autoregressive decode flow
        let config = KVCacheConfig::new(1, 4, 32, 256, 8);
        let batch = config.batch_size;
        let n_heads = config.n_heads;
        let d_head = config.d_head;

        // Initial prefill with 10 tokens
        let prefill_len = 10;
        let k_prefill = QuantizedTensor::new(
            Array4::<i32>::ones((batch, n_heads, prefill_len, d_head)),
            ScaleInfo::PerHead(Array1::from_vec(vec![0.1; n_heads])),
            8,
        );
        let v_prefill = k_prefill.clone();

        let mut cache = KVCache::from_prefill(&k_prefill, &v_prefill, config).unwrap();
        assert_eq!(cache.current_length(), 10);

        // Simulate 20 autoregressive decode steps
        for step in 0..20 {
            let k_new = QuantizedTensor::new(
                Array4::<i32>::ones((batch, n_heads, 1, d_head)) * (step as i32),
                ScaleInfo::PerHead(Array1::from_vec(vec![0.1; n_heads])),
                8,
            );
            let v_new = k_new.clone();

            cache.append(&k_new, &v_new).unwrap();
        }

        assert_eq!(cache.current_length(), 30); // 10 prefill + 20 decode
        assert_eq!(cache.remaining_capacity(), 256 - 30);
    }
}
