//! SmolLM3 End-to-End Integration Tests
//!
//! TDD tests for complete SmolLM3 integration (SDS-SMOL Phase 4-5).
//! These tests verify that all components work together correctly.

use ndarray::Array2;

use sds_quantization::{
    attention::{TernaryAttention, TernaryAttentionConfig},
    layers::{FFNActivation, FFNType},
    rope::RoPEConfig,
    transformer::{NormType, TernaryBlock, TernaryBlockConfig, TernaryModelConfig},
    weight_loader::WeightNames,
};

// ============================================================================
// Test 4.1: Full model configuration
// ============================================================================

/// Test SmolLM3 config values match specification
#[test]
fn test_smollm3_config() {
    let config = TernaryModelConfig::smollm3_3b();

    assert_eq!(config.vocab_size, 128256);
    assert_eq!(config.d_model, 2048);
    assert_eq!(config.n_layers, 36);
    assert_eq!(config.n_heads, 16);
    assert_eq!(config.n_kv_heads, Some(4));
    assert_eq!(config.intermediate_size, 11008);
    assert_eq!(config.max_seq_len, 65536);

    // Verify RoPE configuration
    assert!(config.rope_config.is_some());
    let rope = config.rope_config.as_ref().unwrap();
    assert_eq!(rope.theta, 5_000_000.0);
    assert_eq!(rope.dim, 128); // d_head = 2048/16

    // Verify RoPE pattern
    assert!(config.rope_pattern.is_some());
}

/// Test all SmolLM3 config properties
#[test]
fn test_smollm3_config_all_properties() {
    let config = TernaryModelConfig::smollm3_3b();

    // Norm settings
    assert!(matches!(config.norm_type, NormType::RMSNorm));
    assert_eq!(config.norm_eps, 1e-6);

    // FFN settings
    assert!(matches!(config.ffn_type, FFNType::Gated));
    assert!(matches!(config.activation, FFNActivation::SiLU));

    // Embedding settings
    assert!(config.tie_embeddings);
}

// ============================================================================
// Test 4.2: Weight naming
// ============================================================================

/// Test SmolLM3 weight naming convention
#[test]
fn test_smollm3_weight_names() {
    let names = WeightNames::smollm3();

    assert_eq!(names.token_embedding, "model.embed_tokens.weight");
    assert!(names.position_embedding.is_empty()); // Uses RoPE, not learned positions
    assert_eq!(names.final_norm_weight, "model.norm.weight");
    assert!(names.lm_head.is_none()); // Tied embeddings
}

/// Test SmolLM3 layer weight names
#[test]
fn test_smollm3_layer_weight_names() {
    let names = WeightNames::smollm3();

    // Test layer formatting
    let q_proj = names.layer_weight(&names.layer_format.q_proj, 5);
    assert_eq!(q_proj, "model.layers.5.self_attn.q_proj.weight");

    let k_proj = names.layer_weight(&names.layer_format.k_proj, 10);
    assert_eq!(k_proj, "model.layers.10.self_attn.k_proj.weight");

    let gate_proj = names.layer_weight(names.layer_format.gate_proj.as_ref().unwrap(), 15);
    assert_eq!(gate_proj, "model.layers.15.mlp.gate_proj.weight");
}

/// Test all layer weight name patterns
#[test]
fn test_smollm3_all_layer_weights() {
    let names = WeightNames::smollm3();

    // Attention weights
    assert!(names.layer_format.q_proj.contains("self_attn.q_proj"));
    assert!(names.layer_format.k_proj.contains("self_attn.k_proj"));
    assert!(names.layer_format.v_proj.contains("self_attn.v_proj"));
    assert!(names.layer_format.o_proj.contains("self_attn.o_proj"));

    // FFN weights
    assert!(names.layer_format.gate_proj.is_some()); // Gated FFN
    assert!(names.layer_format.up_proj.contains("mlp.up_proj"));
    assert!(names.layer_format.down_proj.contains("mlp.down_proj"));

    // Norm weights
    assert!(names
        .layer_format
        .attn_norm_weight
        .contains("input_layernorm"));
    assert!(names
        .layer_format
        .ffn_norm_weight
        .contains("post_attention_layernorm"));
    assert!(names.layer_format.attn_norm_bias.is_none()); // RMSNorm has no bias
}

// ============================================================================
// Test 4.3: GQA + RoPE interaction
// ============================================================================

/// Test that GQA and RoPE config work together correctly
#[test]
fn test_gqa_rope_config_interaction() {
    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };

    let config = TernaryAttentionConfig::new(64, 4)
        .with_kv_heads(2)
        .with_rope(rope_config);

    // Verify GQA settings
    assert_eq!(config.n_kv_heads, 2);
    assert_eq!(config.n_kv_groups(), 2); // 4 heads / 2 kv_heads

    // Verify RoPE settings
    assert!(config.rope_config.is_some());
    assert_eq!(config.rope_config.as_ref().unwrap().theta, 10000.0);
}

/// Test GQA attention forward with different KV head counts
#[test]
fn test_gqa_forward_shape() {
    let config = TernaryAttentionConfig::new(64, 4).with_kv_heads(2);

    // Create attention with GQA
    let q = Array2::from_shape_fn((64, 64), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((64, 32), |(i, j)| {
        // Reduced for GQA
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
// Test 4.4: Block with selective RoPE
// ============================================================================

/// Test block config with RoPE enabled
#[test]
fn test_block_config_with_rope() {
    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };

    let block_config = TernaryBlockConfig::new(64, 4, 256)
        .with_kv_heads(2)
        .with_rope(rope_config)
        .with_use_rope(true);

    assert!(block_config.use_rope);
    assert!(block_config.rope_config.is_some());
    assert_eq!(block_config.n_kv_heads, Some(2));
}

/// Test block config with RoPE disabled
#[test]
fn test_block_config_without_rope() {
    let block_config = TernaryBlockConfig::new(64, 4, 256)
        .with_kv_heads(2)
        .with_use_rope(false);

    assert!(!block_config.use_rope);
    assert_eq!(block_config.n_kv_heads, Some(2));
}

/// Test model generates block configs with mixed RoPE pattern
#[test]
fn test_model_block_configs_mixed_rope() {
    let config = TernaryModelConfig::smollm3_3b();

    // Verify [1,1,1,0] pattern for first 8 layers
    for i in 0..8 {
        let block_config = config.block_config_for_layer(i);
        let expected_rope = (i % 4) != 3;
        assert_eq!(block_config.use_rope, expected_rope, "Layer {} mismatch", i);
    }
}

// ============================================================================
// Test 4.5: Full model integration
// ============================================================================

/// Test model with all SmolLM3 features
#[test]
fn test_full_smollm3_integration() {
    let config = TernaryModelConfig::smollm3_3b();

    // Verify all required fields are present
    assert!(config.n_kv_heads.is_some());
    assert!(config.rope_config.is_some());
    assert!(config.rope_pattern.is_some());

    // Verify d_head calculation
    let d_head = config.d_model / config.n_heads;
    assert_eq!(d_head, 128);

    // Verify GQA ratio
    let n_kv_heads = config.n_kv_heads.unwrap();
    let n_kv_groups = config.n_heads / n_kv_heads;
    assert_eq!(n_kv_groups, 4); // 16 heads / 4 kv_heads
}

/// Test model config can generate all block configs
#[test]
fn test_model_generates_all_block_configs() {
    let config = TernaryModelConfig::smollm3_3b();

    for layer in 0..config.n_layers {
        let block_config = config.block_config_for_layer(layer);

        // Verify GQA settings propagate
        assert_eq!(block_config.n_kv_heads, Some(4));

        // Verify RoPE settings based on pattern
        let expected_rope = (layer % 4) != 3;
        assert_eq!(block_config.use_rope, expected_rope, "Layer {}", layer);
    }
}

// ============================================================================
// Test 4.6: TernaryBlock with GQA
// ============================================================================

/// Test creating a gated GQA block with RoPE enabled
#[test]
fn test_block_gated_gqa_with_rope() {
    let d_model = 64;
    let n_heads = 4;
    let n_kv_heads = 2;
    let intermediate = 256;

    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };

    let block_config = TernaryBlockConfig::new(d_model, n_heads, intermediate)
        .with_kv_heads(n_kv_heads)
        .with_rope(rope_config)
        .with_use_rope(true);

    // Create attention weights - K/V reduced for GQA
    let d_kv = d_model / n_heads * n_kv_heads; // 64/4*2 = 32
    let q = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((d_model, d_kv), |(i, j)| {
        ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
    });
    let v = Array2::from_shape_fn((d_model, d_kv), |(i, j)| {
        ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
    });
    let o = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
        ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
    });

    // Create FFN weights
    let gate = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
        ((i * 31 + j * 3) % 100) as f32 / 100.0 - 0.5
    });
    let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
        ((i * 37 + j * 2) % 100) as f32 / 100.0 - 0.5
    });
    let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
        ((i * 41 + j) % 100) as f32 / 100.0 - 0.5
    });

    let block = TernaryBlock::gated_gqa(q, k, v, o, gate, up, down, None, None, block_config);

    // Forward pass
    let x = Array2::from_shape_fn((8, d_model), |(i, j)| (i + j) as f32 * 0.01);
    let output = block.forward(&x, 1, 8);

    assert_eq!(output.shape(), &[8, d_model]);
    for &v in output.iter() {
        assert!(v.is_finite());
    }
}

/// Test creating a gated GQA block without RoPE
#[test]
fn test_block_gated_gqa_without_rope() {
    let d_model = 64;
    let n_heads = 4;
    let n_kv_heads = 2;
    let intermediate = 256;

    let block_config = TernaryBlockConfig::new(d_model, n_heads, intermediate)
        .with_kv_heads(n_kv_heads)
        .with_use_rope(false);

    let d_kv = d_model / n_heads * n_kv_heads;
    let q = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
        ((i * 17 + j * 13) % 100) as f32 / 100.0 - 0.5
    });
    let k = Array2::from_shape_fn((d_model, d_kv), |(i, j)| {
        ((i * 19 + j * 11) % 100) as f32 / 100.0 - 0.5
    });
    let v = Array2::from_shape_fn((d_model, d_kv), |(i, j)| {
        ((i * 23 + j * 7) % 100) as f32 / 100.0 - 0.5
    });
    let o = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
        ((i * 29 + j * 5) % 100) as f32 / 100.0 - 0.5
    });
    let gate = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
        ((i * 31 + j * 3) % 100) as f32 / 100.0 - 0.5
    });
    let up = Array2::from_shape_fn((d_model, intermediate), |(i, j)| {
        ((i * 37 + j * 2) % 100) as f32 / 100.0 - 0.5
    });
    let down = Array2::from_shape_fn((intermediate, d_model), |(i, j)| {
        ((i * 41 + j) % 100) as f32 / 100.0 - 0.5
    });

    let block = TernaryBlock::gated_gqa(q, k, v, o, gate, up, down, None, None, block_config);

    let x = Array2::from_shape_fn((8, d_model), |(i, j)| (i + j) as f32 * 0.01);
    let output = block.forward(&x, 1, 8);

    assert_eq!(output.shape(), &[8, d_model]);
    for &v in output.iter() {
        assert!(v.is_finite());
    }
}

/// Test mixed RoPE pattern with gated GQA blocks
#[test]
fn test_blocks_mixed_rope_pattern_gqa() {
    let config = TernaryModelConfig::smollm3_3b();

    // Test first 4 layers follow [1,1,1,0] pattern
    for layer in 0..4 {
        let block_config = config.block_config_for_layer(layer);
        let expected_rope = (layer % 4) != 3;

        assert_eq!(
            block_config.use_rope, expected_rope,
            "Layer {} RoPE mismatch",
            layer
        );
        assert_eq!(
            block_config.n_kv_heads,
            Some(4),
            "Layer {} KV heads mismatch",
            layer
        );
    }
}

// ============================================================================
// Test 4.7: Attention numerical stability
// ============================================================================

/// Test that attention scores remain bounded with GQA
#[test]
fn test_attention_score_stability() {
    let config = TernaryAttentionConfig::new(64, 4).with_kv_heads(2);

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

    // Test with longer sequence
    let x = Array2::from_shape_fn((64, 64), |(i, j)| (i + j) as f32 * 0.01);
    let output = attn.forward(&x, 1, 64);

    // All outputs should be bounded (not exploding)
    let max_val = output.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        max_val < 1000.0,
        "Output values exploding: max = {}",
        max_val
    );

    for &v in output.iter() {
        assert!(v.is_finite());
    }
}
