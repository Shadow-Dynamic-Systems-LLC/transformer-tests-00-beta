//! Selective RoPE Pattern Tests
//!
//! TDD tests for SmolLM3's selective RoPE pattern (SDS-SMOL Phase 3).
//! SmolLM3 uses pattern [1,1,1,0] × 9 where every 4th layer skips RoPE.

use sds_quantization::transformer::TernaryModelConfig;

// ============================================================================
// Test 3.1: SmolLM3 RoPE pattern
// ============================================================================

/// Test SmolLM3 pattern: [RoPE, RoPE, RoPE, NoRoPE] × 9
#[test]
fn test_smollm3_rope_pattern() {
    let config = TernaryModelConfig::smollm3_3b();

    // Pattern: [RoPE, RoPE, RoPE, NoRoPE] × 9
    // Layers 0,1,2: RoPE    Layers 4,5,6: RoPE
    // Layer 3: NoRoPE       Layer 7: NoRoPE

    assert!(config.uses_rope(0), "Layer 0 should use RoPE");
    assert!(config.uses_rope(1), "Layer 1 should use RoPE");
    assert!(config.uses_rope(2), "Layer 2 should use RoPE");
    assert!(!config.uses_rope(3), "Layer 3 should NOT use RoPE");

    assert!(config.uses_rope(4), "Layer 4 should use RoPE");
    assert!(config.uses_rope(5), "Layer 5 should use RoPE");
    assert!(config.uses_rope(6), "Layer 6 should use RoPE");
    assert!(!config.uses_rope(7), "Layer 7 should NOT use RoPE");
}

/// Test that pattern continues through all 36 layers
#[test]
fn test_smollm3_rope_pattern_all_layers() {
    let config = TernaryModelConfig::smollm3_3b();

    // Check all 36 layers follow the [1,1,1,0] pattern
    for i in 0..36 {
        let expected_rope = (i % 4) != 3;
        assert_eq!(
            config.uses_rope(i),
            expected_rope,
            "Layer {} should {} RoPE",
            i,
            if expected_rope { "use" } else { "NOT use" }
        );
    }
}

/// Test last layer (35) follows pattern
#[test]
fn test_smollm3_rope_last_layer() {
    let config = TernaryModelConfig::smollm3_3b();

    // Layer 35 = 35 % 4 = 3, so should NOT use RoPE
    assert!(!config.uses_rope(35), "Layer 35 (last) should NOT use RoPE");
}

// ============================================================================
// Test 3.2: Layer count verification
// ============================================================================

/// Verify correct count of RoPE and NoRoPE layers
#[test]
fn test_all_layers_pattern_count() {
    let config = TernaryModelConfig::smollm3_3b();

    let rope_count: usize = (0..36).filter(|&i| config.uses_rope(i)).count();
    let no_rope_count = 36 - rope_count;

    // 9 layers without RoPE (every 4th layer: 3, 7, 11, 15, 19, 23, 27, 31, 35)
    assert_eq!(no_rope_count, 9, "Should have 9 layers without RoPE");
    assert_eq!(rope_count, 27, "Should have 27 layers with RoPE");
}

/// List all NoRoPE layers explicitly
#[test]
fn test_no_rope_layer_indices() {
    let config = TernaryModelConfig::smollm3_3b();

    let no_rope_layers: Vec<usize> = (0..36).filter(|&i| !config.uses_rope(i)).collect();

    // Every 4th layer starting from 3: 3, 7, 11, 15, 19, 23, 27, 31, 35
    let expected = vec![3, 7, 11, 15, 19, 23, 27, 31, 35];
    assert_eq!(no_rope_layers, expected);
}

// ============================================================================
// Test 3.3: Block configuration with pattern
// ============================================================================

/// Test block config inherits RoPE setting from pattern
#[test]
fn test_block_rope_config() {
    let model_config = TernaryModelConfig::smollm3_3b();

    // Layer 0 should have RoPE
    let block0_config = model_config.block_config_for_layer(0);
    assert!(block0_config.use_rope, "Block 0 should use RoPE");
    assert!(
        block0_config.rope_config.is_some(),
        "Block 0 should have RoPE config"
    );

    // Layer 3 should NOT have RoPE
    let block3_config = model_config.block_config_for_layer(3);
    assert!(!block3_config.use_rope, "Block 3 should NOT use RoPE");
}

/// Test block configs for multiple layers
#[test]
fn test_block_rope_configs_multiple() {
    let model_config = TernaryModelConfig::smollm3_3b();

    for i in 0..36 {
        let block_config = model_config.block_config_for_layer(i);
        let expected_rope = (i % 4) != 3;

        assert_eq!(
            block_config.use_rope, expected_rope,
            "Block {} use_rope mismatch",
            i
        );
    }
}

// ============================================================================
// Test 3.4: Pattern configuration
// ============================================================================

/// Test custom RoPE pattern
#[test]
fn test_custom_rope_pattern() {
    use sds_quantization::rope::RoPEConfig;

    // Create config with custom pattern [1, 0] (every other layer)
    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };
    let config = TernaryModelConfig::new(100, 64, 4, 4, 256, 128)
        .with_rope_config(rope_config)
        .with_rope_pattern(vec![true, false]);

    assert!(config.uses_rope(0), "Layer 0 should use RoPE");
    assert!(!config.uses_rope(1), "Layer 1 should NOT use RoPE");
    assert!(config.uses_rope(2), "Layer 2 should use RoPE");
    assert!(!config.uses_rope(3), "Layer 3 should NOT use RoPE");
}

/// Test all-RoPE pattern (no skipping)
#[test]
fn test_all_rope_pattern() {
    use sds_quantization::rope::RoPEConfig;

    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };
    let config = TernaryModelConfig::new(100, 64, 4, 4, 256, 128)
        .with_rope_config(rope_config)
        .with_rope_pattern(vec![true]);

    for i in 0..4 {
        assert!(config.uses_rope(i), "Layer {} should use RoPE", i);
    }
}

/// Test no-RoPE pattern (all layers skip)
#[test]
fn test_no_rope_pattern() {
    let config = TernaryModelConfig::new(100, 64, 4, 4, 256, 128).with_rope_pattern(vec![false]);

    for i in 0..4 {
        assert!(!config.uses_rope(i), "Layer {} should NOT use RoPE", i);
    }
}

/// Test model config without rope_pattern (defaults to all RoPE if RoPE config exists)
#[test]
fn test_default_rope_pattern_with_rope_config() {
    use sds_quantization::rope::RoPEConfig;

    let rope_config = RoPEConfig {
        theta: 10000.0,
        dim: 16,
        rotary_pairs: 16 / 2,
        max_seq_len: 128,
        scaling: None,
    };

    let config = TernaryModelConfig::new(100, 64, 4, 4, 256, 128).with_rope_config(rope_config);

    // Without explicit pattern, all layers should use RoPE
    for i in 0..4 {
        assert!(
            config.uses_rope(i),
            "Layer {} should use RoPE by default",
            i
        );
    }
}

/// Test model config without rope (defaults to no RoPE)
#[test]
fn test_default_no_rope() {
    let config = TernaryModelConfig::new(100, 64, 4, 4, 256, 128);

    // Without RoPE config, uses_rope should return false
    for i in 0..4 {
        assert!(
            !config.uses_rope(i),
            "Layer {} should NOT use RoPE without config",
            i
        );
    }
}

// ============================================================================
// Test 3.5: SmolLM3 config preset
// ============================================================================

/// Test full SmolLM3 config
#[test]
fn test_smollm3_config_preset() {
    let config = TernaryModelConfig::smollm3_3b();

    assert_eq!(config.vocab_size, 128256);
    assert_eq!(config.d_model, 2048);
    assert_eq!(config.n_layers, 36);
    assert_eq!(config.n_heads, 16);
    assert_eq!(config.n_kv_heads, Some(4));
    assert_eq!(config.intermediate_size, 11008);
    assert_eq!(config.max_seq_len, 65536);

    // RoPE config
    assert!(config.rope_config.is_some());
    let rope = config.rope_config.as_ref().unwrap();
    assert_eq!(rope.theta, 5_000_000.0);

    // RoPE pattern
    assert!(config.rope_pattern.is_some());
    assert_eq!(
        config.rope_pattern.as_ref().unwrap(),
        &vec![true, true, true, false]
    );
}

/// Test SmolLM3 tie embeddings setting
#[test]
fn test_smollm3_tie_embeddings() {
    let config = TernaryModelConfig::smollm3_3b();
    assert!(config.tie_embeddings, "SmolLM3 should tie embeddings");
}

/// Test SmolLM3 norm settings
#[test]
fn test_smollm3_norm_settings() {
    use sds_quantization::layers::FFNType;
    use sds_quantization::transformer::NormType;

    let config = TernaryModelConfig::smollm3_3b();

    assert!(matches!(config.norm_type, NormType::RMSNorm));
    assert_eq!(config.norm_eps, 1e-6);
    assert!(matches!(config.ffn_type, FFNType::Gated));
}

// ============================================================================
// Test 3.6: Edge cases
// ============================================================================

/// Test pattern with layer index beyond model layers
#[test]
fn test_rope_pattern_beyond_layers() {
    let config = TernaryModelConfig::smollm3_3b();

    // Even beyond 36 layers, the pattern should continue to work
    // Layer 36 = 36 % 4 = 0, so should use RoPE
    assert!(config.uses_rope(36));
    // Layer 39 = 39 % 4 = 3, so should NOT use RoPE
    assert!(!config.uses_rope(39));
}

/// Test empty rope pattern handling
#[test]
#[should_panic]
fn test_empty_rope_pattern_panics() {
    // Empty pattern should panic
    TernaryModelConfig::new(100, 64, 4, 4, 256, 128).with_rope_pattern(vec![]);
}
