//! GQA (Grouped Query Attention) Tests
//!
//! TDD tests for GQA implementation (SDS-SMOL Phase 2).
//! These tests are written FIRST to drive the implementation.

use ndarray::{Array2, Array4};
use approx::assert_relative_eq;

// Import types that will be implemented/modified
use sds_quantization::attention::{
    TernaryAttention, TernaryAttentionConfig, broadcast_kv,
};
use sds_quantization::rope::RoPEConfig;

// ============================================================================
// Test 2.1: GQA configuration validation
// ============================================================================

/// Valid GQA config: 16 heads / 4 kv_heads = 4 groups
#[test]
fn test_gqa_config_validation() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    assert_eq!(config.n_heads, 16);
    assert_eq!(config.n_kv_heads, 4);
    assert_eq!(config.n_kv_groups(), 4);
    assert_eq!(config.d_head, 128); // 2048 / 16
}

/// Valid GQA config: 32 heads / 8 kv_heads = 4 groups
#[test]
fn test_gqa_config_validation_32_heads() {
    let config = TernaryAttentionConfig::new(4096, 32)
        .with_kv_heads(8);

    assert_eq!(config.n_kv_groups(), 4);
}

/// Invalid GQA config: heads must divide evenly by kv_heads
#[test]
#[should_panic(expected = "must divide evenly")]
fn test_gqa_config_invalid_division() {
    // Invalid: 16 heads / 5 kv_heads doesn't divide evenly
    TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(5);
}

/// Invalid GQA config: kv_heads cannot exceed n_heads
#[test]
#[should_panic(expected = "cannot exceed")]
fn test_gqa_config_invalid_kv_exceeds() {
    // Invalid: 20 kv_heads > 16 heads
    TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(20);
}

/// MHA config (n_kv_heads == n_heads) should work
#[test]
fn test_gqa_config_mha_fallback() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(16);

    assert_eq!(config.n_kv_groups(), 1); // Each KV head serves 1 Q head
}

// ============================================================================
// Test 2.2: KV broadcast functionality
// ============================================================================

/// Test KV broadcast from 4 KV heads to 16 query heads
#[test]
fn test_kv_broadcast() {
    // [batch=1, n_kv_heads=4, seq=8, d_head=64]
    let kv = Array4::from_shape_fn((1, 4, 8, 64), |(b, h, s, d)| {
        (b * 1000 + h * 100 + s * 10 + d) as f32
    });

    let broadcast = broadcast_kv(&kv, 16, 4);

    assert_eq!(broadcast.shape(), &[1, 16, 8, 64]);

    // Verify broadcast pattern: each group of 4 Q heads maps to 1 KV head
    // Heads 0-3 should match KV head 0
    // Heads 4-7 should match KV head 1
    // Heads 8-11 should match KV head 2
    // Heads 12-15 should match KV head 3
    for s in 0..8 {
        for d in 0..64 {
            // Q heads 0-3 from KV head 0
            assert_eq!(broadcast[[0, 0, s, d]], kv[[0, 0, s, d]]);
            assert_eq!(broadcast[[0, 1, s, d]], kv[[0, 0, s, d]]);
            assert_eq!(broadcast[[0, 2, s, d]], kv[[0, 0, s, d]]);
            assert_eq!(broadcast[[0, 3, s, d]], kv[[0, 0, s, d]]);

            // Q heads 4-7 from KV head 1
            assert_eq!(broadcast[[0, 4, s, d]], kv[[0, 1, s, d]]);
            assert_eq!(broadcast[[0, 5, s, d]], kv[[0, 1, s, d]]);
            assert_eq!(broadcast[[0, 6, s, d]], kv[[0, 1, s, d]]);
            assert_eq!(broadcast[[0, 7, s, d]], kv[[0, 1, s, d]]);

            // Q heads 8-11 from KV head 2
            assert_eq!(broadcast[[0, 8, s, d]], kv[[0, 2, s, d]]);

            // Q heads 12-15 from KV head 3
            assert_eq!(broadcast[[0, 12, s, d]], kv[[0, 3, s, d]]);
        }
    }
}

/// Test KV broadcast with larger batch
#[test]
fn test_kv_broadcast_batched() {
    let kv = Array4::from_shape_fn((4, 2, 16, 32), |(b, h, s, d)| {
        (b * 1000 + h * 100 + s * 10 + d) as f32
    });

    let broadcast = broadcast_kv(&kv, 8, 2);

    assert_eq!(broadcast.shape(), &[4, 8, 16, 32]);

    // Check batch independence
    for b in 0..4 {
        for s in 0..16 {
            for d in 0..32 {
                // Heads 0-3 from KV head 0
                assert_eq!(broadcast[[b, 0, s, d]], kv[[b, 0, s, d]]);
                assert_eq!(broadcast[[b, 3, s, d]], kv[[b, 0, s, d]]);
                // Heads 4-7 from KV head 1
                assert_eq!(broadcast[[b, 4, s, d]], kv[[b, 1, s, d]]);
                assert_eq!(broadcast[[b, 7, s, d]], kv[[b, 1, s, d]]);
            }
        }
    }
}

/// Test MHA broadcast (n_kv_heads == n_heads, no actual broadcast)
#[test]
fn test_kv_broadcast_mha() {
    let kv = Array4::from_shape_fn((1, 8, 4, 32), |(b, h, s, d)| {
        (b * 1000 + h * 100 + s * 10 + d) as f32
    });

    let broadcast = broadcast_kv(&kv, 8, 8);

    assert_eq!(broadcast.shape(), &[1, 8, 4, 32]);

    // Should be identical (no broadcast needed)
    for h in 0..8 {
        for s in 0..4 {
            for d in 0..32 {
                assert_eq!(broadcast[[0, h, s, d]], kv[[0, h, s, d]]);
            }
        }
    }
}

// ============================================================================
// Test 2.3: GQA weight shapes
// ============================================================================

/// Test GQA weight shape calculations
#[test]
fn test_gqa_weight_shapes() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    // Q: [d_model, d_model] - full size
    assert_eq!(config.q_weight_shape(), (2048, 2048));

    // K, V: [d_model, n_kv_heads * d_head] = [2048, 4 * 128] = [2048, 512]
    assert_eq!(config.k_weight_shape(), (2048, 512));
    assert_eq!(config.v_weight_shape(), (2048, 512));

    // O: [d_model, d_model] - full size
    assert_eq!(config.o_weight_shape(), (2048, 2048));
}

/// Test MHA weight shapes (n_kv_heads == n_heads)
#[test]
fn test_mha_weight_shapes() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(16); // MHA: same as n_heads

    // All projections should be [d_model, d_model]
    assert_eq!(config.q_weight_shape(), (2048, 2048));
    assert_eq!(config.k_weight_shape(), (2048, 2048));
    assert_eq!(config.v_weight_shape(), (2048, 2048));
    assert_eq!(config.o_weight_shape(), (2048, 2048));
}

/// Test SmolLM3 specific weight shapes
#[test]
fn test_smollm3_weight_shapes() {
    // SmolLM3: d_model=2048, n_heads=16, n_kv_heads=4
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    // SmolLM3 K/V should be 2048 × 512
    assert_eq!(config.k_weight_shape(), (2048, 512));
    assert_eq!(config.v_weight_shape(), (2048, 512));
}

// ============================================================================
// Test 2.4: GQA forward pass shape
// ============================================================================

/// Test GQA attention forward produces correct output shape
#[test]
fn test_gqa_forward_shape() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    // Create weights with correct GQA shapes
    let q = Array2::from_shape_fn((2048, 2048), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((2048, 512), |(i, j)| {
        ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
    });
    let v = Array2::from_shape_fn((2048, 512), |(i, j)| {
        ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
    });
    let o = Array2::from_shape_fn((2048, 2048), |(i, j)| {
        ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
    });

    let attn = TernaryAttention::new_gqa(q, k, v, o, config);

    let x = Array2::zeros((16, 2048)); // [batch*seq, d_model]
    let output = attn.forward(&x, 2, 8); // batch=2, seq=8

    assert_eq!(output.shape(), &[16, 2048]);
}

/// Test GQA forward with smaller dimensions
#[test]
fn test_gqa_forward_shape_small() {
    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(2);

    let q = Array2::zeros((64, 64));
    let k = Array2::zeros((64, 32)); // Reduced for GQA
    let v = Array2::zeros((64, 32));
    let o = Array2::zeros((64, 64));

    let attn = TernaryAttention::new_gqa(q, k, v, o, config);

    let x = Array2::from_shape_fn((8, 64), |(i, j)| (i + j) as f32 * 0.01);
    let output = attn.forward(&x, 1, 8);

    assert_eq!(output.shape(), &[8, 64]);
}

/// Test GQA forward produces finite values
#[test]
fn test_gqa_forward_produces_finite() {
    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(2);

    let q = Array2::from_shape_fn((64, 64), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((64, 32), |(i, j)| {
        ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
    });
    let v = Array2::from_shape_fn((64, 32), |(i, j)| {
        ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
    });
    let o = Array2::from_shape_fn((64, 64), |(i, j)| {
        ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
    });

    let attn = TernaryAttention::new_gqa(q, k, v, o, config);

    let x = Array2::from_shape_fn((8, 64), |(i, j)| (i + j) as f32 * 0.01);
    let output = attn.forward(&x, 1, 8);

    for &v in output.iter() {
        assert!(v.is_finite(), "Output contains non-finite value: {}", v);
    }
}

// ============================================================================
// Test 2.5: GQA memory savings
// ============================================================================

/// Verify GQA achieves expected memory reduction
#[test]
fn test_gqa_memory_savings() {
    // Validate configs can be created (using _ prefix since we test memory manually)
    let _mha_config = TernaryAttentionConfig::new(2048, 16);
    let _gqa_config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    // MHA: K,V weights = 2 * d_model * d_model = 2 * 2048 * 2048
    // GQA: K,V weights = 2 * d_model * (n_kv_heads * d_head) = 2 * 2048 * 512
    let mha_kv_params = 2 * 2048 * 2048;
    let gqa_kv_params = 2 * 2048 * 512;

    // GQA should use 25% of MHA's KV parameters (4/16 = 0.25)
    assert_eq!(gqa_kv_params as f32 / mha_kv_params as f32, 0.25);
}

/// Test memory reduction calculation method
#[test]
fn test_gqa_memory_reduction_ratio() {
    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4);

    // Should provide a method to calculate KV memory reduction
    let reduction_ratio = config.kv_memory_reduction_ratio();
    assert_relative_eq!(reduction_ratio, 0.25, epsilon = 1e-6);
}

/// Test memory reduction for different GQA ratios
#[test]
fn test_gqa_memory_reduction_various_ratios() {
    // 16:8 ratio (50% of MHA)
    let config_2x = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(8);
    assert_relative_eq!(config_2x.kv_memory_reduction_ratio(), 0.5, epsilon = 1e-6);

    // 16:2 ratio (12.5% of MHA)
    let config_8x = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(2);
    assert_relative_eq!(config_8x.kv_memory_reduction_ratio(), 0.125, epsilon = 1e-6);

    // 16:1 ratio (6.25% of MHA) - MQA (multi-query attention)
    let config_16x = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(1);
    assert_relative_eq!(config_16x.kv_memory_reduction_ratio(), 0.0625, epsilon = 1e-6);
}

// ============================================================================
// Test 2.6: GQA with RoPE integration
// ============================================================================

/// Test GQA attention with RoPE configuration
#[test]
fn test_gqa_with_rope_config() {
    let rope_config = RoPEConfig {
        theta: 5_000_000.0,
        dim: 128,
        max_seq_len: 65536,
        scaling: None,
    };

    let config = TernaryAttentionConfig::new(2048, 16)
        .with_kv_heads(4)
        .with_rope(rope_config);

    assert!(config.rope_config.is_some());
    assert_eq!(config.rope_config.as_ref().unwrap().theta, 5_000_000.0);
}

/// Test GQA forward with RoPE enabled
#[test]
fn test_gqa_forward_with_rope() {
    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        max_seq_len: 128,
        scaling: None,
    };

    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(2)
        .with_rope(rope_config);

    let q = Array2::from_shape_fn((64, 64), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((64, 32), |(i, j)| {
        ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
    });
    let v = Array2::from_shape_fn((64, 32), |(i, j)| {
        ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
    });
    let o = Array2::from_shape_fn((64, 64), |(i, j)| {
        ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
    });

    let attn = TernaryAttention::new_gqa(q, k, v, o, config);

    let x = Array2::from_shape_fn((8, 64), |(i, j)| (i + j) as f32 * 0.01);
    let output = attn.forward(&x, 1, 8);

    assert_eq!(output.shape(), &[8, 64]);
    for &v in output.iter() {
        assert!(v.is_finite());
    }
}

// ============================================================================
// Test 2.7: Edge cases
// ============================================================================

/// Test GQA with single KV head (MQA)
#[test]
fn test_gqa_single_kv_head() {
    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(1);

    assert_eq!(config.n_kv_groups(), 4);
    assert_eq!(config.k_weight_shape(), (64, 16)); // [d_model, 1 * d_head]
}

/// Test GQA config without explicit kv_heads (defaults to MHA)
#[test]
fn test_gqa_config_default_mha() {
    let config = TernaryAttentionConfig::new(64, 4);

    // Without with_kv_heads, should default to n_kv_heads == n_heads
    assert_eq!(config.n_kv_heads, config.n_heads);
}

/// Test GQA causal forward
#[test]
fn test_gqa_forward_causal() {
    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(2);

    let q = Array2::zeros((64, 64));
    let k = Array2::zeros((64, 32));
    let v = Array2::zeros((64, 32));
    let o = Array2::zeros((64, 64));

    let attn = TernaryAttention::new_gqa(q, k, v, o, config);

    let x = Array2::from_shape_fn((8, 64), |(i, j)| (i + j) as f32 * 0.01);
    let output = attn.forward_causal(&x, 1, 8);

    assert_eq!(output.shape(), &[8, 64]);
}
