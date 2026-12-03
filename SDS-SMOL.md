# SDS-SMOL: SmolLM3 Support Specification

## Overview

This specification defines the implementation plan for SmolLM3-3B support in the SDS ternary inference engine. SmolLM3 introduces architectural features not present in GPT-2 or standard Llama models, requiring extensions to the current implementation.

**Target Model:** HuggingFaceTB/SmolLM3-3B (3B parameters)

---

## SmolLM3-3B Architecture

| Parameter | Value | Current Support |
|-----------|-------|-----------------|
| Hidden size | 2048 | ✅ Supported |
| Intermediate size | 11008 | ✅ Supported |
| Layers | 36 | ✅ Supported |
| Query heads | 16 | ✅ Supported |
| **KV heads** | **4 (GQA)** | ❌ Required |
| Vocab size | 128,256 | ✅ Supported |
| Max positions | 65,536 | ⚠️ Memory concern |
| Activation | SiLU | ✅ Supported |
| Norm | RMSNorm (eps=1e-6) | ✅ Supported |
| **Position encoding** | **RoPE (theta=5M)** | ❌ Required |
| **RoPE pattern** | **[1,1,1,0] × 9** | ❌ Required |
| Tie embeddings | True | ✅ Supported |
| Gated FFN | Yes | ✅ Supported |

---

## Implementation Phases

### Phase 1: Rotary Position Embeddings (RoPE)

**New Module:** `src/rope.rs`

RoPE applies rotational transformations to Q and K tensors based on position, enabling length generalization without learned position embeddings.

#### 1.1 RoPE Configuration

```rust
pub struct RoPEConfig {
    /// Base frequency (5,000,000 for SmolLM3)
    pub theta: f32,
    /// Dimension to apply RoPE (typically d_head)
    pub dim: usize,
    /// Maximum sequence length for precomputation
    pub max_seq_len: usize,
    /// Scaling type for extended context
    pub scaling: Option<RoPEScaling>,
}

pub enum RoPEScaling {
    /// Linear scaling
    Linear { factor: f32 },
    /// YARN scaling for long context
    Yarn { factor: f32, original_max_len: usize },
}
```

#### 1.2 RoPE Implementation

**Formula (SDS-SMOL §1.2):**
```
RoPE(x, pos) = x * cos(pos * θ_i) + rotate_half(x) * sin(pos * θ_i)

where:
  θ_i = theta^(-2i/d) for dimension pair i
  rotate_half swaps and negates pairs: [x0, x1, x2, x3] → [-x1, x0, -x3, x2]
```

#### 1.3 Precomputed Frequency Table

For efficiency, precompute `cos` and `sin` tables:
```rust
pub struct RoPECache {
    /// Cosine values [max_seq_len, dim/2]
    cos_cached: Array2<f32>,
    /// Sine values [max_seq_len, dim/2]
    sin_cached: Array2<f32>,
    /// Configuration
    config: RoPEConfig,
}
```

---

### Phase 2: Grouped Query Attention (GQA)

**Modified:** `src/attention.rs`

GQA reduces KV cache memory by using fewer KV heads than query heads. Each KV head serves multiple query heads.

#### 2.1 GQA Configuration

```rust
pub struct TernaryAttentionConfig {
    pub d_model: usize,
    pub n_heads: usize,
    /// Number of KV heads (must divide n_heads evenly)
    pub n_kv_heads: usize,
    pub d_head: usize,
    pub ternary_method: TernaryMethod,
    /// RoPE configuration (None for learned positions)
    pub rope_config: Option<RoPEConfig>,
    /// Whether this layer uses RoPE (for selective pattern)
    pub use_rope: bool,
}
```

#### 2.2 GQA Computation

**Key change:** K and V are projected to `[batch, n_kv_heads, seq, d_head]`, then broadcast to match query heads.

```rust
// n_kv_groups = n_heads / n_kv_heads (e.g., 16/4 = 4)
// Each KV head serves 4 query heads

// Broadcast K/V: [batch, n_kv_heads, seq, d_head] → [batch, n_heads, seq, d_head]
fn broadcast_kv(kv: &Array4<f32>, n_heads: usize, n_kv_heads: usize) -> Array4<f32>;
```

#### 2.3 Memory Savings

| Model | Standard MHA | GQA (4:1) | Savings |
|-------|-------------|-----------|---------|
| KV cache per layer | 2 × n_heads × seq × d_head | 2 × n_kv_heads × seq × d_head | 75% |
| SmolLM3 @ 64K seq | 2 × 16 × 65536 × 128 = 256MB | 2 × 4 × 65536 × 128 = 64MB | 192MB/layer |

---

### Phase 3: Selective RoPE Pattern

SmolLM3 uses a unique pattern where every 4th layer skips RoPE:

```
Layer pattern: [RoPE, RoPE, RoPE, NoRoPE] × 9
Layers 0,1,2: RoPE    Layers 4,5,6: RoPE    ... Layer 35: NoRoPE
Layer 3: NoRoPE       Layer 7: NoRoPE       ...
```

#### 3.1 Pattern Configuration

```rust
pub struct SmolLM3Config {
    /// RoPE application pattern (true = use RoPE)
    pub rope_pattern: Vec<bool>,
    /// No-RoPE layer interval (4 for SmolLM3)
    pub no_rope_interval: usize,
}

impl SmolLM3Config {
    pub fn uses_rope(&self, layer_idx: usize) -> bool {
        // Pattern: [1,1,1,0] repeated
        (layer_idx % self.no_rope_interval) != (self.no_rope_interval - 1)
    }
}
```

---

### Phase 4: Weight Loading Updates

**Modified:** `src/weight_loader.rs`

#### 4.1 SmolLM3 Weight Names

```rust
impl WeightNames {
    pub fn smollm3() -> Self {
        Self {
            token_embedding: "model.embed_tokens.weight".to_string(),
            position_embedding: None, // Uses RoPE, no learned positions
            final_norm_weight: "model.norm.weight".to_string(),
            final_norm_bias: None,
            lm_head: None, // Tied embeddings
            layer_format: LayerWeightFormat {
                q_proj: "model.layers.{layer}.self_attn.q_proj.weight".to_string(),
                k_proj: "model.layers.{layer}.self_attn.k_proj.weight".to_string(),
                v_proj: "model.layers.{layer}.self_attn.v_proj.weight".to_string(),
                o_proj: "model.layers.{layer}.self_attn.o_proj.weight".to_string(),
                gate_proj: Some("model.layers.{layer}.mlp.gate_proj.weight".to_string()),
                up_proj: "model.layers.{layer}.mlp.up_proj.weight".to_string(),
                down_proj: "model.layers.{layer}.mlp.down_proj.weight".to_string(),
                attn_norm_weight: "model.layers.{layer}.input_layernorm.weight".to_string(),
                attn_norm_bias: None,
                ffn_norm_weight: "model.layers.{layer}.post_attention_layernorm.weight".to_string(),
                ffn_norm_bias: None,
            },
        }
    }
}
```

#### 4.2 GQA Weight Shapes

| Projection | Standard Shape | GQA Shape (SmolLM3) |
|------------|---------------|---------------------|
| Q | [d_model, d_model] | [d_model, d_model] |
| K | [d_model, d_model] | [d_model, n_kv_heads × d_head] = [2048, 512] |
| V | [d_model, d_model] | [d_model, n_kv_heads × d_head] = [2048, 512] |
| O | [d_model, d_model] | [d_model, d_model] |

---

### Phase 5: Model Configuration

**Modified:** `src/transformer.rs`

```rust
impl TernaryModelConfig {
    pub fn smollm3_3b() -> Self {
        Self {
            vocab_size: 128256,
            d_model: 2048,
            n_layers: 36,
            n_heads: 16,
            n_kv_heads: Some(4), // New: GQA support
            intermediate_size: 11008,
            max_seq_len: 65536,
            norm_type: NormType::RMSNorm,
            norm_eps: 1e-6,
            ffn_type: FFNType::Gated,
            activation: FFNActivation::SiLU,
            ternary_method: TernaryMethod::TernaryA,
            tie_embeddings: true,
            rope_config: Some(RoPEConfig {
                theta: 5_000_000.0,
                dim: 128, // d_head
                max_seq_len: 65536,
                scaling: None,
            }),
            rope_pattern: Some(vec![true, true, true, false]), // [1,1,1,0]
        }
    }
}
```

---

## Test-Driven Development (TDD) Process

All features must have **failing tests written before implementation**.

### TDD Workflow

1. **Write failing test** → Red
2. **Implement minimum code** → Green
3. **Refactor** → Clean
4. **Repeat**

### Phase 1 Tests: RoPE

```rust
// tests/rope_tests.rs - WRITE THESE FIRST (they will fail)

#[cfg(test)]
mod rope_tests {
    use super::*;

    // === Test 1.1: RoPE frequency computation ===
    #[test]
    fn test_rope_frequencies() {
        let config = RoPEConfig {
            theta: 10000.0,
            dim: 8,
            max_seq_len: 100,
            scaling: None,
        };
        let cache = RoPECache::new(&config);

        // θ_i = theta^(-2i/d)
        // For i=0: 10000^(-0/8) = 1.0
        // For i=1: 10000^(-2/8) = 10000^(-0.25) ≈ 0.1
        assert_relative_eq!(cache.inv_freq[0], 1.0, epsilon = 1e-5);
        assert!(cache.inv_freq[1] < 1.0);
    }

    // === Test 1.2: RoPE rotation correctness ===
    #[test]
    fn test_rope_rotate_half() {
        let x = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let rotated = rotate_half(&x);

        // [-x1, x0, -x3, x2]
        assert_eq!(rotated.to_vec(), vec![-2.0, 1.0, -4.0, 3.0]);
    }

    // === Test 1.3: RoPE position invariance ===
    #[test]
    fn test_rope_relative_positions() {
        let config = RoPEConfig::default();
        let cache = RoPECache::new(&config);

        // RoPE(q, pos1) · RoPE(k, pos2) should depend only on (pos1 - pos2)
        let q = Array2::from_shape_fn((1, 64), |(_, j)| j as f32 * 0.1);
        let k = q.clone();

        let q_rot_0 = cache.apply(&q, 0);
        let k_rot_5 = cache.apply(&k, 5);
        let score_05 = dot(&q_rot_0, &k_rot_5);

        let q_rot_10 = cache.apply(&q, 10);
        let k_rot_15 = cache.apply(&k, 15);
        let score_1015 = dot(&q_rot_10, &k_rot_15);

        // Same relative position (5) should give same score
        assert_relative_eq!(score_05, score_1015, epsilon = 1e-4);
    }

    // === Test 1.4: RoPE output shape ===
    #[test]
    fn test_rope_output_shape() {
        let config = RoPEConfig {
            theta: 5_000_000.0,
            dim: 128,
            max_seq_len: 1024,
            scaling: None,
        };
        let cache = RoPECache::new(&config);

        let q = Array4::zeros((2, 16, 32, 128)); // [batch, heads, seq, d_head]
        let k = Array4::zeros((2, 4, 32, 128));  // GQA: fewer KV heads

        let positions: Vec<usize> = (0..32).collect();
        let (q_rot, k_rot) = cache.apply_qk(&q, &k, &positions);

        assert_eq!(q_rot.shape(), &[2, 16, 32, 128]);
        assert_eq!(k_rot.shape(), &[2, 4, 32, 128]);
    }

    // === Test 1.5: SmolLM3 theta value ===
    #[test]
    fn test_smollm3_rope_theta() {
        let config = RoPEConfig::smollm3();
        assert_eq!(config.theta, 5_000_000.0);
    }
}
```

### Phase 2 Tests: GQA

```rust
// tests/gqa_tests.rs - WRITE THESE FIRST (they will fail)

#[cfg(test)]
mod gqa_tests {
    use super::*;

    // === Test 2.1: GQA configuration validation ===
    #[test]
    fn test_gqa_config_validation() {
        // Valid: 16 heads / 4 kv_heads = 4 groups
        let config = TernaryAttentionConfig::new(2048, 16)
            .with_kv_heads(4);
        assert_eq!(config.n_kv_groups(), 4);
    }

    #[test]
    #[should_panic(expected = "must divide evenly")]
    fn test_gqa_config_invalid() {
        // Invalid: 16 heads / 5 kv_heads doesn't divide evenly
        TernaryAttentionConfig::new(2048, 16)
            .with_kv_heads(5);
    }

    // === Test 2.2: KV broadcast ===
    #[test]
    fn test_kv_broadcast() {
        let kv = Array4::from_shape_fn((1, 4, 8, 64), |(b, h, s, d)| {
            (b * 1000 + h * 100 + s * 10 + d) as f32
        });

        let broadcast = broadcast_kv(&kv, 16, 4);

        assert_eq!(broadcast.shape(), &[1, 16, 8, 64]);

        // Heads 0-3 should match KV head 0
        // Heads 4-7 should match KV head 1, etc.
        for s in 0..8 {
            for d in 0..64 {
                assert_eq!(broadcast[[0, 0, s, d]], kv[[0, 0, s, d]]);
                assert_eq!(broadcast[[0, 3, s, d]], kv[[0, 0, s, d]]);
                assert_eq!(broadcast[[0, 4, s, d]], kv[[0, 1, s, d]]);
                assert_eq!(broadcast[[0, 7, s, d]], kv[[0, 1, s, d]]);
            }
        }
    }

    // === Test 2.3: GQA weight shapes ===
    #[test]
    fn test_gqa_weight_shapes() {
        let config = TernaryAttentionConfig::new(2048, 16)
            .with_kv_heads(4);

        // Q: [d_model, d_model]
        assert_eq!(config.q_weight_shape(), (2048, 2048));

        // K, V: [d_model, n_kv_heads * d_head] = [2048, 4 * 128] = [2048, 512]
        assert_eq!(config.k_weight_shape(), (2048, 512));
        assert_eq!(config.v_weight_shape(), (2048, 512));

        // O: [d_model, d_model]
        assert_eq!(config.o_weight_shape(), (2048, 2048));
    }

    // === Test 2.4: GQA forward pass shape ===
    #[test]
    fn test_gqa_forward_shape() {
        let config = TernaryAttentionConfig::new(2048, 16)
            .with_kv_heads(4);

        let q = Array2::zeros((2048, 2048));
        let k = Array2::zeros((2048, 512));
        let v = Array2::zeros((2048, 512));
        let o = Array2::zeros((2048, 2048));

        let attn = TernaryAttention::new_gqa(q, k, v, o, config);

        let x = Array2::zeros((16, 2048)); // [batch*seq, d_model]
        let output = attn.forward(&x, 2, 8); // batch=2, seq=8

        assert_eq!(output.shape(), &[16, 2048]);
    }

    // === Test 2.5: GQA memory reduction ===
    #[test]
    fn test_gqa_memory_savings() {
        let mha_config = TernaryAttentionConfig::new(2048, 16);
        let gqa_config = TernaryAttentionConfig::new(2048, 16)
            .with_kv_heads(4);

        // MHA: K,V weights = 2 * d_model * d_model = 2 * 2048 * 2048
        // GQA: K,V weights = 2 * d_model * (n_kv_heads * d_head) = 2 * 2048 * 512
        let mha_kv_params = 2 * 2048 * 2048;
        let gqa_kv_params = 2 * 2048 * 512;

        assert_eq!(gqa_kv_params as f32 / mha_kv_params as f32, 0.25);
    }
}
```

### Phase 3 Tests: Selective RoPE

```rust
// tests/selective_rope_tests.rs - WRITE THESE FIRST (they will fail)

#[cfg(test)]
mod selective_rope_tests {
    use super::*;

    // === Test 3.1: SmolLM3 pattern ===
    #[test]
    fn test_smollm3_rope_pattern() {
        let config = SmolLM3Config::default();

        // Pattern: [RoPE, RoPE, RoPE, NoRoPE] × 9
        assert!(config.uses_rope(0));   // Layer 0: RoPE
        assert!(config.uses_rope(1));   // Layer 1: RoPE
        assert!(config.uses_rope(2));   // Layer 2: RoPE
        assert!(!config.uses_rope(3));  // Layer 3: NoRoPE
        assert!(config.uses_rope(4));   // Layer 4: RoPE
        assert!(!config.uses_rope(7));  // Layer 7: NoRoPE
        assert!(!config.uses_rope(35)); // Layer 35: NoRoPE (last layer)
    }

    // === Test 3.2: All 36 layers ===
    #[test]
    fn test_all_layers_pattern() {
        let config = SmolLM3Config::default();

        let rope_count: usize = (0..36).filter(|&i| config.uses_rope(i)).count();
        let no_rope_count = 36 - rope_count;

        // 9 layers without RoPE (every 4th layer)
        assert_eq!(no_rope_count, 9);
        assert_eq!(rope_count, 27);
    }

    // === Test 3.3: Block creation with pattern ===
    #[test]
    fn test_block_rope_config() {
        let model_config = TernaryModelConfig::smollm3_3b();

        // Layer 0 should have RoPE
        let block0_config = model_config.block_config(0);
        assert!(block0_config.use_rope);

        // Layer 3 should NOT have RoPE
        let block3_config = model_config.block_config(3);
        assert!(!block3_config.use_rope);
    }
}
```

### Phase 4 Tests: Integration

```rust
// tests/smollm3_integration.rs - WRITE THESE FIRST (they will fail)

#[cfg(test)]
mod smollm3_integration {
    use super::*;

    // === Test 4.1: Full model config ===
    #[test]
    fn test_smollm3_config() {
        let config = TernaryModelConfig::smollm3_3b();

        assert_eq!(config.vocab_size, 128256);
        assert_eq!(config.d_model, 2048);
        assert_eq!(config.n_layers, 36);
        assert_eq!(config.n_heads, 16);
        assert_eq!(config.n_kv_heads, Some(4));
        assert_eq!(config.intermediate_size, 11008);
        assert!(config.rope_config.is_some());
    }

    // === Test 4.2: Weight naming ===
    #[test]
    fn test_smollm3_weight_names() {
        let names = WeightNames::smollm3();

        assert_eq!(
            names.layer_weight(&names.layer_format.q_proj, 5),
            "model.layers.5.self_attn.q_proj.weight"
        );
    }

    // === Test 4.3: Synthetic model forward ===
    #[test]
    fn test_smollm3_forward_synthetic() {
        // Create small synthetic model with SmolLM3 architecture
        let config = TernaryModelConfig::new(
            100,   // vocab_size (small for testing)
            64,    // d_model
            4,     // n_layers
            4,     // n_heads
            256,   // intermediate_size
            128,   // max_seq_len
        )
        .with_kv_heads(2)  // GQA: 4 heads / 2 kv_heads = 2 groups
        .with_rope(RoPEConfig::new(10000.0, 16, 128))
        .with_rope_pattern(vec![true, true, true, false]);

        let model = create_synthetic_model(&config);

        let tokens = vec![vec![1u32, 2, 3, 4]];
        let logits = model.forward(&tokens);

        assert_eq!(logits.shape(), &[4, 100]);

        // All values should be finite
        for &v in logits.iter() {
            assert!(v.is_finite());
        }
    }

    // === Test 4.4: GQA + RoPE interaction ===
    #[test]
    fn test_gqa_rope_interaction() {
        let config = TernaryAttentionConfig::new(64, 4)
            .with_kv_heads(2)
            .with_rope(RoPEConfig::new(10000.0, 16, 128));

        // Create attention with GQA and RoPE
        let q = Array2::zeros((64, 64));
        let k = Array2::zeros((64, 32)); // Reduced for GQA
        let v = Array2::zeros((64, 32));
        let o = Array2::zeros((64, 64));

        let attn = TernaryAttention::new_gqa(q, k, v, o, config);

        let x = Array2::from_shape_fn((8, 64), |(i, j)| (i + j) as f32 * 0.01);
        let output = attn.forward(&x, 1, 8);

        assert_eq!(output.shape(), &[8, 64]);
    }
}
```

---

## Completion Requirements

### Functional Requirements

| ID | Requirement | Acceptance Criteria |
|----|-------------|---------------------|
| FR-1 | RoPE implementation | All Phase 1 tests pass |
| FR-2 | GQA implementation | All Phase 2 tests pass |
| FR-3 | Selective RoPE pattern | All Phase 3 tests pass |
| FR-4 | SmolLM3 config preset | `TernaryModelConfig::smollm3_3b()` creates valid config |
| FR-5 | Weight loading | Can load SmolLM3 weights with correct shapes |
| FR-6 | Forward pass | Model produces valid logits for input tokens |
| FR-7 | Inference | Can generate tokens using inference engine |

### Non-Functional Requirements

| ID | Requirement | Acceptance Criteria |
|----|-------------|---------------------|
| NFR-1 | Memory efficiency | GQA reduces KV cache by 75% vs MHA |
| NFR-2 | Numerical stability | No NaN/Inf in forward pass |
| NFR-3 | Test coverage | >90% line coverage for new code |
| NFR-4 | Documentation | All public APIs documented |
| NFR-5 | No regressions | All existing 255 tests still pass |

---

## Testing Strategy

### Unit Tests (per module)

| Module | Test Count (min) | Focus |
|--------|------------------|-------|
| `rope.rs` | 10 | Frequency computation, rotation, caching |
| `attention.rs` (GQA) | 8 | Broadcast, shapes, forward pass |
| `transformer.rs` | 5 | Config, pattern application |
| `weight_loader.rs` | 5 | Naming, shapes |

### Integration Tests

```rust
// tests/smollm3_e2e.rs

#[test]
fn test_smollm3_end_to_end() {
    // 1. Create SmolLM3 config
    let config = TernaryModelConfig::smollm3_3b();

    // 2. Load weights (synthetic for testing)
    let weights = create_synthetic_weights(&config);

    // 3. Build model
    let model = ModelLoader::build_model(weights, config, ...);

    // 4. Create inference engine
    let mut engine = InferenceEngine::new(model);

    // 5. Generate tokens
    let result = engine.generate(&[1, 2, 3], &GenerationConfig::new(10));

    // 6. Verify
    assert!(result.tokens.len() > 3);
    assert!(result.stats.tokens_per_second > 0.0);
}
```

### Property Tests

```rust
// Property: RoPE preserves vector norms (approximately)
proptest! {
    #[test]
    fn prop_rope_preserves_norm(
        values in prop::collection::vec(-10.0f32..10.0, 64),
        position in 0usize..1000,
    ) {
        let x = Array1::from_vec(values);
        let config = RoPEConfig::default();
        let cache = RoPECache::new(&config);

        let x_rotated = cache.apply_1d(&x, position);

        let norm_before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_after: f32 = x_rotated.iter().map(|v| v * v).sum::<f32>().sqrt();

        // RoPE is a rotation, should preserve norm
        prop_assert!((norm_before - norm_after).abs() < 1e-4);
    }
}

// Property: GQA broadcast is correct
proptest! {
    #[test]
    fn prop_gqa_broadcast_correct(
        n_heads in (4usize..=32).prop_filter("divisible by 4", |n| n % 4 == 0),
    ) {
        let n_kv_heads = n_heads / 4;
        let kv = Array4::from_shape_fn((1, n_kv_heads, 8, 64), |(_, h, s, d)| {
            (h * 1000 + s * 10 + d) as f32
        });

        let broadcast = broadcast_kv(&kv, n_heads, n_kv_heads);

        // Each group of 4 heads should have same KV values
        for group in 0..n_kv_heads {
            for head_in_group in 0..4 {
                let head = group * 4 + head_in_group;
                for s in 0..8 {
                    for d in 0..64 {
                        prop_assert_eq!(broadcast[[0, head, s, d]], kv[[0, group, s, d]]);
                    }
                }
            }
        }
    }
}
```

---

## Implementation Order

1. **Write all failing tests first** (TDD Red phase)
2. Implement `src/rope.rs` (make RoPE tests pass)
3. Modify `src/attention.rs` for GQA (make GQA tests pass)
4. Add selective pattern to `src/transformer.rs` (make pattern tests pass)
5. Update `src/weight_loader.rs` (make loading tests pass)
6. Integration testing
7. Documentation and cleanup

---

## File Changes Summary

| File | Change Type | Description |
|------|-------------|-------------|
| `src/rope.rs` | **New** | RoPE implementation |
| `src/attention.rs` | Modify | Add GQA support |
| `src/transformer.rs` | Modify | Add n_kv_heads, RoPE config, pattern |
| `src/weight_loader.rs` | Modify | Add SmolLM3 naming |
| `src/lib.rs` | Modify | Export new types |
| `tests/rope_tests.rs` | **New** | RoPE unit tests |
| `tests/gqa_tests.rs` | **New** | GQA unit tests |
| `tests/smollm3_e2e.rs` | **New** | Integration tests |

---

## Success Metrics

| Metric | Target |
|--------|--------|
| All new tests pass | 100% |
| Existing tests pass | 100% (255 tests) |
| Test coverage (new code) | >90% |
| Memory reduction (GQA) | 75% vs MHA |
| No regressions | 0 failures |
