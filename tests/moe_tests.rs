//! MoE (Mixture-of-Experts) Tests
//!
//! Test-driven development for MoE components and Gemma4 configuration.
//! These tests drive the implementation of sparse FFN layers and configuration parsing.

#[cfg(test)]
use sds_quantization::{
    moe::{MoeExpert, MoeRouter, MoeSparseFFN},
    gemma4::{Gemma4Config, LayerType},
    weight_loader::WeightNames,
};
use ndarray::Array2;
use approx::assert_abs_diff_eq;

// ============================================================================
// Helper Functions
// ============================================================================

/// Create a small MoeSparseFFN for testing
/// hidden_size=8, n_experts=4, top_k=2, moe_intermediate=4
fn create_test_moe_ffn() -> MoeSparseFFN {
    let hidden_size = 8;
    let n_experts = 4;
    let top_k = 2;
    let moe_intermediate = 4;

    // Create router weights [n_experts, hidden_size]
    let router_weights = Array2::from_shape_vec(
        (n_experts, hidden_size),
        vec![
            1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0,  // Expert 0
            0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0, 0.0,  // Expert 1
            0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.0,  // Expert 2
            0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.5,  // Expert 3
        ]
    ).expect("Valid router shape");

    let router = MoeRouter::new(router_weights);

    // Create experts
    let mut experts = Vec::new();
    for i in 0..n_experts {
        let gate_proj = Array2::from_elem((moe_intermediate, hidden_size), 0.1 * (i as f32 + 1.0));
        let up_proj = Array2::from_elem((moe_intermediate, hidden_size), 0.2 * (i as f32 + 1.0));
        let down_proj = Array2::from_elem((hidden_size, moe_intermediate), 0.3 * (i as f32 + 1.0));

        experts.push(MoeExpert::new(gate_proj, up_proj, down_proj));
    }

    MoeSparseFFN::new(router, experts, top_k)
}

// ============================================================================
// MoeRouter Tests
// ============================================================================

#[test]
fn test_router_output_shape() {
    let hidden_size = 8;
    let n_experts = 4;
    let top_k = 2;
    let batch_size = 3;

    // Create router weights [n_experts, hidden_size]
    let weights = Array2::from_elem((n_experts, hidden_size), 1.0);
    let router = MoeRouter::new(weights);

    // Create input [batch_size, hidden_size]
    let input = Array2::from_elem((batch_size, hidden_size), 0.5);

    let (indices, scores) = router.route(&input, top_k);

    // Check outer dimensions match batch size
    assert_eq!(indices.len(), batch_size);
    assert_eq!(scores.len(), batch_size);

    // Check inner dimensions match top_k
    for i in 0..batch_size {
        assert_eq!(indices[i].len(), top_k);
        assert_eq!(scores[i].len(), top_k);
    }
}

#[test]
fn test_router_top_k_distinct() {
    let hidden_size = 6;
    let n_experts = 5;
    let top_k = 3;

    let weights = Array2::from_elem((n_experts, hidden_size), 1.0);
    let router = MoeRouter::new(weights);

    let input = Array2::from_elem((2, hidden_size), 0.7);
    let (indices, _) = router.route(&input, top_k);

    // Check that each token's top_k expert indices are distinct
    for token_indices in &indices {
        let mut sorted_indices = token_indices.clone();
        sorted_indices.sort();
        // Remove consecutive duplicates and check length
        sorted_indices.dedup();
        assert_eq!(sorted_indices.len(), top_k, "Expert indices should be distinct");
    }
}

#[test]
fn test_router_scores_positive() {
    let hidden_size = 4;
    let n_experts = 3;
    let top_k = 2;

    let weights = Array2::from_elem((n_experts, hidden_size), 0.5);
    let router = MoeRouter::new(weights);

    let input = Array2::from_elem((1, hidden_size), 1.0);
    let (_, scores) = router.route(&input, top_k);

    // All scores should be positive (softmax outputs)
    for token_scores in &scores {
        for &score in token_scores {
            assert!(score > 0.0, "Scores should be positive");
        }
    }
}

#[test]
fn test_router_top_k_1() {
    let hidden_size = 4;
    let n_experts = 3;
    let top_k = 1;

    let weights = Array2::from_elem((n_experts, hidden_size), 1.0);
    let router = MoeRouter::new(weights);

    let input = Array2::from_elem((2, hidden_size), 0.3);
    let (indices, scores) = router.route(&input, top_k);

    // Each token should get exactly one expert
    for i in 0..2 {
        assert_eq!(indices[i].len(), 1);
        assert_eq!(scores[i].len(), 1);
    }
}

#[test]
fn test_router_uniform_weights() {
    let hidden_size = 4;
    let n_experts = 4;
    let top_k = 2;

    // All-zero router weights make all experts have equal logits
    let weights = Array2::zeros((n_experts, hidden_size));
    let router = MoeRouter::new(weights);

    let input = Array2::from_elem((3, hidden_size), 1.0);
    let (indices, _) = router.route(&input, top_k);

    // With equal logits, should consistently route to first k experts (indices 0, 1)
    for token_indices in &indices {
        let mut sorted = token_indices.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1], "Should route to first k experts when logits are equal");
    }
}

// ============================================================================
// MoeExpert Tests
// ============================================================================

#[test]
fn test_expert_output_shape() {
    let hidden_size = 6;
    let moe_intermediate = 4;

    let gate_proj = Array2::from_elem((moe_intermediate, hidden_size), 0.1);
    let up_proj = Array2::from_elem((moe_intermediate, hidden_size), 0.2);
    let down_proj = Array2::from_elem((hidden_size, moe_intermediate), 0.3);

    let expert = MoeExpert::new(gate_proj, up_proj, down_proj);

    // Input: [1, hidden_size]
    let input = Array2::from_elem((1, hidden_size), 0.5);
    let output = expert.forward(&input);

    // Output should be [1, hidden_size]
    assert_eq!(output.dim(), (1, hidden_size));
}

#[test]
fn test_expert_zero_input() {
    let hidden_size = 4;
    let moe_intermediate = 3;

    let gate_proj = Array2::from_elem((moe_intermediate, hidden_size), 1.0);
    let up_proj = Array2::from_elem((moe_intermediate, hidden_size), 1.0);
    let down_proj = Array2::from_elem((hidden_size, moe_intermediate), 1.0);

    let expert = MoeExpert::new(gate_proj, up_proj, down_proj);

    // All-zero input should produce all-zero output
    let input = Array2::zeros((1, hidden_size));
    let output = expert.forward(&input);

    for i in 0..output.dim().0 {
        for j in 0..output.dim().1 {
            assert_abs_diff_eq!(output[[i, j]], 0.0, epsilon = 1e-6);
        }
    }
}

#[test]
fn test_expert_gating() {
    let hidden_size = 4;
    let moe_intermediate = 3;

    // Gate projection all-zeros will make silu(gate(x)) = silu(0) = 0
    let gate_proj = Array2::zeros((moe_intermediate, hidden_size));
    // Up projection is nonzero
    let up_proj = Array2::from_elem((moe_intermediate, hidden_size), 1.0);
    let down_proj = Array2::from_elem((hidden_size, moe_intermediate), 1.0);

    let expert = MoeExpert::new(gate_proj, up_proj, down_proj);

    let input = Array2::from_elem((1, hidden_size), 1.0);
    let output = expert.forward(&input);

    // Since gate kills everything (silu(0) = 0), output should be zero
    for i in 0..output.dim().0 {
        for j in 0..output.dim().1 {
            assert_abs_diff_eq!(output[[i, j]], 0.0, epsilon = 1e-6);
        }
    }
}

// ============================================================================
// MoeSparseFFN Tests
// ============================================================================

#[test]
fn test_moe_ffn_output_shape() {
    let moe_ffn = create_test_moe_ffn();
    let seq_len = 5;
    let hidden_size = 8;

    let input = Array2::from_elem((seq_len, hidden_size), 0.3);
    let output = moe_ffn.forward(&input);

    // Output should match input shape: [seq_len, hidden_size]
    assert_eq!(output.dim(), (seq_len, hidden_size));
}

#[test]
fn test_moe_ffn_single_token() {
    let moe_ffn = create_test_moe_ffn();
    let seq_len = 1;
    let hidden_size = 8;

    let input = Array2::from_elem((seq_len, hidden_size), 0.5);
    let output = moe_ffn.forward(&input);

    assert_eq!(output.dim(), (1, hidden_size));
}

#[test]
fn test_moe_ffn_batch() {
    let moe_ffn = create_test_moe_ffn();
    let seq_len = 4;
    let hidden_size = 8;

    let input = Array2::from_elem((seq_len, hidden_size), 0.7);
    let output = moe_ffn.forward(&input);

    assert_eq!(output.dim(), (seq_len, hidden_size));
}

#[test]
fn test_moe_ffn_accessor_n_experts() {
    let moe_ffn = create_test_moe_ffn();
    assert_eq!(moe_ffn.n_experts(), 4);
}

#[test]
fn test_moe_ffn_accessor_top_k() {
    let moe_ffn = create_test_moe_ffn();
    assert_eq!(moe_ffn.top_k(), 2);
}

#[test]
fn test_moe_ffn_accessor_hidden_size() {
    let moe_ffn = create_test_moe_ffn();
    assert_eq!(moe_ffn.hidden_size(), 8);
}

#[test]
fn test_moe_ffn_zero_input_gives_zero() {
    let moe_ffn = create_test_moe_ffn();
    let seq_len = 3;
    let hidden_size = 8;

    let input = Array2::zeros((seq_len, hidden_size));
    let output = moe_ffn.forward(&input);

    // All-zero input should produce all-zero output due to gating
    for i in 0..output.dim().0 {
        for j in 0..output.dim().1 {
            assert_abs_diff_eq!(output[[i, j]], 0.0, epsilon = 1e-6);
        }
    }
}

// ============================================================================
// Gemma4Config Tests
// ============================================================================

const GEMMA4_CONFIG_JSON: &str = r#"{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "num_experts": 90,
  "text_config": {
    "hidden_size": 2816,
    "intermediate_size": 2112,
    "moe_intermediate_size": 704,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 2,
    "num_hidden_layers": 30,
    "num_experts": 90,
    "top_k_experts": 8,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 1024,
    "rms_norm_eps": 1e-6,
    "vocab_size": 262144,
    "tie_word_embeddings": true,
    "model_type": "gemma4_text",
    "layer_types": [
      "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
      "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
      "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
      "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
      "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"
    ]
  }
}"#;

#[test]
fn test_gemma4_config_parse_basic() {
    let config = Gemma4Config::from_json(GEMMA4_CONFIG_JSON).expect("Should parse successfully");

    assert_eq!(config.text_config.num_hidden_layers, 30);
    assert_eq!(config.num_experts, 90);
    assert_eq!(config.text_config.top_k_experts, 8);
}

#[test]
fn test_gemma4_config_dimensions() {
    let config = Gemma4Config::from_json(GEMMA4_CONFIG_JSON).expect("Should parse successfully");

    assert_eq!(config.text_config.hidden_size, 2816);
    assert_eq!(config.text_config.moe_intermediate_size, 704);
    assert_eq!(config.text_config.head_dim, 256);
}

#[test]
fn test_gemma4_config_layer_types() {
    let config = Gemma4Config::from_json(GEMMA4_CONFIG_JSON).expect("Should parse successfully");

    let layer_types = &config.text_config.layer_types;
    assert_eq!(layer_types.len(), 30);

    // Check specific positions
    assert!(matches!(layer_types[0], LayerType::SlidingAttention));
    assert!(matches!(layer_types[5], LayerType::FullAttention));
    assert!(matches!(layer_types[11], LayerType::FullAttention));
    assert!(matches!(layer_types[29], LayerType::FullAttention));
}

#[test]
fn test_gemma4_config_full_attention_positions() {
    let config = Gemma4Config::from_json(GEMMA4_CONFIG_JSON).expect("Should parse successfully");

    let layer_types = &config.text_config.layer_types;
    let full_attention_indices: Vec<usize> = layer_types.iter()
        .enumerate()
        .filter(|(_, &ref layer_type)| matches!(layer_type, LayerType::FullAttention))
        .map(|(i, _)| i)
        .collect();

    // Should be exactly 5 full-attention layers at indices 5, 11, 17, 23, 29
    assert_eq!(full_attention_indices.len(), 5);
    assert_eq!(full_attention_indices, vec![5, 11, 17, 23, 29]);
}

#[test]
fn test_gemma4_config_tied_embeddings() {
    let config = Gemma4Config::from_json(GEMMA4_CONFIG_JSON).expect("Should parse successfully");

    assert_eq!(config.text_config.tie_word_embeddings, true);
}

#[test]
fn test_gemma4_config_invalid_json() {
    let result = Gemma4Config::from_json("not json");
    assert!(result.is_err(), "Should return error for invalid JSON");
}

// ============================================================================
// WeightNames Tests
// ============================================================================

#[test]
fn test_weight_names_gemma4_embedding() {
    let weight_names = WeightNames::gemma4();
    assert_eq!(
        weight_names.token_embedding,
        "model.language_model.embed_tokens.weight"
    );
}

#[test]
fn test_weight_names_gemma4_final_norm() {
    let weight_names = WeightNames::gemma4();
    assert_eq!(weight_names.final_norm_weight, "model.language_model.norm.weight");
    assert_eq!(weight_names.final_norm_bias, None);
}

#[test]
fn test_weight_names_gemma4_no_lm_head() {
    let weight_names = WeightNames::gemma4();
    // lm_head is None due to tied embeddings
    assert_eq!(weight_names.lm_head, None);
}

#[test]
fn test_weight_names_gemma4_q_proj_layer0() {
    let weight_names = WeightNames::gemma4();
    let q_proj_name = weight_names.layer_weight(&weight_names.q_proj_template, 0);
    assert_eq!(
        q_proj_name,
        "model.language_model.layers.0.self_attn.q_proj.weight"
    );
}

#[test]
fn test_weight_names_gemma4_q_proj_layer17() {
    let weight_names = WeightNames::gemma4();
    let q_proj_name = weight_names.layer_weight(&weight_names.q_proj_template, 17);
    assert_eq!(
        q_proj_name,
        "model.language_model.layers.17.self_attn.q_proj.weight"
    );
}

#[test]
fn test_weight_names_gemma4_router_names() {
    assert_eq!(
        WeightNames::gemma4_router_proj(0),
        "model.language_model.layers.0.router.proj.weight"
    );
    assert_eq!(
        WeightNames::gemma4_experts_gate_up(5),
        "model.language_model.layers.5.experts.gate_up_proj"
    );
    assert_eq!(
        WeightNames::gemma4_experts_down(29),
        "model.language_model.layers.29.experts.down_proj"
    );
    assert_eq!(
        WeightNames::gemma4_per_expert_scale(3),
        "model.language_model.layers.3.router.per_expert_scale"
    );
}

#[test]
fn test_weight_names_gemma4_model_type() {
    let weight_names = WeightNames::gemma4();
    assert_eq!(weight_names.model_type(), "gemma4");
}