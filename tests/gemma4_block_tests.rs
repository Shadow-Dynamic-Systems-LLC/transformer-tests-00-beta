//! Integration tests for Gemma4Block forward pass

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};
use sds_quantization::gemma4::{
    Gemma4Activation, Gemma4Block, Gemma4LayerWeights, Gemma4RopeConfig, Gemma4TextConfig,
    LayerType,
};

/// Create a test Gemma4Block with minimal dimensions
fn make_test_block(layer_type: LayerType) -> Gemma4Block {
    let hidden_size = 8;
    let n_heads = 2;
    let n_kv_heads = 2;
    let head_dim = 4;
    let global_head_dim = 4;
    let intermediate_size = 8;
    let moe_intermediate_size = 4;
    let num_experts = 4;
    let top_k_experts = 2;
    let sliding_window = 4;
    let rms_norm_eps = 1e-6;

    // Create test config
    let config = Gemma4TextConfig {
        hidden_size,
        num_hidden_layers: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv_heads,
        num_global_key_value_heads: n_kv_heads,
        head_dim,
        global_head_dim,
        intermediate_size,
        moe_intermediate_size,
        hidden_size_per_layer_input: hidden_size,
        vocab_size_per_layer_input: hidden_size,
        num_experts,
        top_k_experts,
        enable_moe_block: true,
        attention_k_eq_v: false,
        hidden_activation: Gemma4Activation::Silu,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
        final_logit_softcap: None,
        sliding_window,
        rms_norm_eps,
        rope_theta: 10000.0,
        sliding_rope: Gemma4RopeConfig::new(10000.0, 1.0),
        full_rope: Gemma4RopeConfig::full_default(),
        layer_types: vec![layer_type],
        vocab_size: 256,
        tie_word_embeddings: true,
    };

    // Attention weights - different shapes based on layer type
    let (q_proj_rows, k_proj_rows, o_proj_cols) = match layer_type {
        LayerType::SlidingAttention => (
            n_heads * head_dim,
            n_kv_heads * head_dim,
            n_heads * head_dim,
        ),
        LayerType::FullAttention => (
            n_heads * global_head_dim,
            n_kv_heads * global_head_dim,
            n_heads * global_head_dim,
        ),
    };

    let q_proj = Array2::from_elem((q_proj_rows, hidden_size), 0.01);
    let k_proj = Array2::from_elem((k_proj_rows, hidden_size), 0.01);
    let v_proj = match layer_type {
        LayerType::SlidingAttention => Some(Array2::from_elem(
            (n_kv_heads * head_dim, hidden_size),
            0.01,
        )),
        LayerType::FullAttention => None,
    };
    let o_proj = Array2::from_elem((hidden_size, o_proj_cols), 0.01);

    let norm_dim = match layer_type {
        LayerType::SlidingAttention => head_dim,
        LayerType::FullAttention => global_head_dim,
    };
    let q_norm = Array1::ones(norm_dim);
    let k_norm = Array1::ones(norm_dim);
    let layer_scalar = 1.0;

    // Layer normalization weights
    let input_layernorm = Array1::ones(hidden_size);
    let post_attention_layernorm = Array1::ones(hidden_size);
    let pre_ffn_norm = Array1::ones(hidden_size);
    let post_ffn_norm = Array1::ones(hidden_size);
    let pre_ffn_norm_2 = Array1::ones(hidden_size);
    let post_ffn_norm_1 = Array1::ones(hidden_size);
    let post_ffn_norm_2 = Array1::ones(hidden_size);

    // Shared dense MLP weights
    let mlp_gate = Array2::from_elem((intermediate_size, hidden_size), 0.01);
    let mlp_up = Array2::from_elem((intermediate_size, hidden_size), 0.01);
    let mlp_down = Array2::from_elem((hidden_size, intermediate_size), 0.01);

    // MoE router weights
    let router_proj = Array2::from_elem((num_experts, hidden_size), 0.01);
    let router_scale = Array1::ones(hidden_size);
    let per_expert_scale = Array1::ones(num_experts);

    // Expert weights - create stacked expert weights
    // experts_gate_up should be [n_experts, 2*moe_intermediate * hidden] = [4, 64]
    let experts_gate_up =
        Array2::from_elem((num_experts, 2 * moe_intermediate_size * hidden_size), 0.01);
    // experts_down should be [n_experts, hidden * moe_intermediate] = [4, 32]
    let experts_down = Array2::from_elem((num_experts, hidden_size * moe_intermediate_size), 0.01);

    let per_layer_input_gate = None;
    let per_layer_projection = None;
    let post_per_layer_input_norm = None;

    let weights = Gemma4LayerWeights {
        layer_idx: 0,
        layer_type,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        layer_scalar,
        input_layernorm,
        post_attention_layernorm,
        pre_ffn_norm,
        post_ffn_norm,
        pre_ffn_norm_2: Some(pre_ffn_norm_2),
        post_ffn_norm_1: Some(post_ffn_norm_1),
        post_ffn_norm_2: Some(post_ffn_norm_2),
        mlp_gate,
        mlp_up,
        mlp_down,
        router_proj: Some(router_proj),
        router_scale: Some(router_scale),
        per_expert_scale: Some(per_expert_scale),
        experts_gate_up: Some(experts_gate_up),
        experts_down: Some(experts_down),
        per_layer_input_gate,
        per_layer_projection,
        post_per_layer_input_norm,
        is_kv_shared_layer: false,
        store_full_length_kv: false,
    };

    Gemma4Block::from_weights(weights, &config)
}

fn make_full_attention_block_with_partial_rope() -> Gemma4Block {
    let hidden_size = 32;
    let n_heads = 2;
    let n_kv_heads = 2;
    let head_dim = 16;
    let intermediate_size = 32;
    let moe_intermediate_size = 8;
    let num_experts = 4;
    let top_k_experts = 2;
    let sliding_window = 4;
    let rms_norm_eps = 1e-6;

    let config = Gemma4TextConfig {
        hidden_size,
        num_hidden_layers: 1,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv_heads,
        num_global_key_value_heads: n_kv_heads,
        head_dim,
        global_head_dim: head_dim,
        intermediate_size,
        moe_intermediate_size,
        hidden_size_per_layer_input: hidden_size,
        vocab_size_per_layer_input: hidden_size,
        num_experts,
        top_k_experts,
        enable_moe_block: true,
        attention_k_eq_v: true,
        hidden_activation: Gemma4Activation::Silu,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
        final_logit_softcap: None,
        sliding_window,
        rms_norm_eps,
        rope_theta: 10000.0,
        sliding_rope: Gemma4RopeConfig::new(10000.0, 1.0),
        // 1/4 partial keeps the rotated portion smaller than head_dim, which
        // would panic if RoPE cache was sized to full head_dim.
        full_rope: Gemma4RopeConfig::new(10000.0, 0.25),
        layer_types: vec![LayerType::FullAttention],
        vocab_size: hidden_size,
        tie_word_embeddings: true,
    };

    let weights = Gemma4LayerWeights {
        layer_idx: 0,
        layer_type: LayerType::FullAttention,
        q_proj: Array2::from_elem((n_heads * head_dim, hidden_size), 0.01),
        k_proj: Array2::from_elem((n_kv_heads * head_dim, hidden_size), 0.01),
        v_proj: None,
        o_proj: Array2::from_elem((hidden_size, n_heads * head_dim), 0.01),
        q_norm: Array1::ones(head_dim),
        k_norm: Array1::ones(head_dim),
        layer_scalar: 1.0,
        input_layernorm: Array1::ones(hidden_size),
        post_attention_layernorm: Array1::ones(hidden_size),
        pre_ffn_norm: Array1::ones(hidden_size),
        post_ffn_norm: Array1::ones(hidden_size),
        pre_ffn_norm_2: Some(Array1::ones(hidden_size)),
        post_ffn_norm_1: Some(Array1::ones(hidden_size)),
        post_ffn_norm_2: Some(Array1::ones(hidden_size)),
        mlp_gate: Array2::from_elem((intermediate_size, hidden_size), 0.0),
        mlp_up: Array2::from_elem((intermediate_size, hidden_size), 0.0),
        mlp_down: Array2::from_elem((hidden_size, intermediate_size), 0.0),
        router_proj: Some(Array2::from_elem((num_experts, hidden_size), 0.01)),
        router_scale: Some(Array1::ones(hidden_size)),
        per_expert_scale: Some(Array1::ones(num_experts)),
        experts_gate_up: Some(Array2::from_elem(
            (num_experts, 2 * moe_intermediate_size * hidden_size),
            0.01,
        )),
        experts_down: Some(Array2::from_elem(
            (num_experts, hidden_size * moe_intermediate_size),
            0.01,
        )),
        per_layer_input_gate: None,
        per_layer_projection: None,
        post_per_layer_input_norm: None,
        is_kv_shared_layer: false,
        store_full_length_kv: false,
    };

    Gemma4Block::from_weights(weights, &config)
}

#[test]
fn test_gemma4_block_output_shape_sliding() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::from_elem((3, 8), 0.1);
    let output = block.forward(&input);
    assert_eq!(output.dim(), (3, 8));
}

#[test]
fn test_gemma4_block_output_shape_full() {
    let block = make_test_block(LayerType::FullAttention);
    let input = Array2::from_elem((3, 8), 0.1);
    let output = block.forward(&input);
    assert_eq!(output.dim(), (3, 8));
}

#[test]
fn test_full_attention_block_with_partial_rope_no_panic() {
    let block = make_full_attention_block_with_partial_rope();
    let input = Array2::from_elem((3, 32), 0.1);
    let output = block.forward(&input);
    assert_eq!(output.dim(), (3, 32));
}

#[test]
fn test_gemma4_block_single_token() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::from_elem((1, 8), 0.1);
    let output = block.forward(&input);
    assert_eq!(output.dim(), (1, 8));
}

#[test]
fn test_gemma4_block_accessor_layer_idx() {
    let block = make_test_block(LayerType::SlidingAttention);
    assert_eq!(block.layer_idx(), 0);
}

#[test]
fn test_gemma4_block_accessor_layer_type() {
    let block = make_test_block(LayerType::SlidingAttention);
    assert_eq!(block.layer_type(), LayerType::SlidingAttention);
}

#[test]
fn test_gemma4_block_accessor_hidden_size() {
    let block = make_test_block(LayerType::SlidingAttention);
    assert_eq!(block.hidden_size(), 8);
}

#[test]
fn test_gemma4_block_zero_input_norms_preserve_shape() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::zeros((2, 8));
    let output = block.forward(&input);
    assert_eq!(output.dim(), (2, 8));
}

#[test]
fn test_gemma4_block_output_not_equal_to_input() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::from_elem((2, 8), 0.1);
    let output = block.forward(&input);

    // Check that at least one element differs by more than 1e-6
    let mut found_difference = false;
    for (inp_val, out_val) in input.iter().zip(output.iter()) {
        if (inp_val - out_val).abs() > 1e-6 {
            found_difference = true;
            break;
        }
    }
    assert!(found_difference, "Output should differ from input");
}

#[test]
fn test_gemma4_block_deterministic() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::from_elem((2, 8), 0.1);
    let output1 = block.forward(&input);
    let output2 = block.forward(&input);

    // Check that outputs are identical
    for (val1, val2) in output1.iter().zip(output2.iter()) {
        assert_abs_diff_eq!(val1, val2, epsilon = 1e-7);
    }
}

#[test]
fn test_gemma4_block_batch_consistency() {
    let block = make_test_block(LayerType::SlidingAttention);

    // Create batch input
    let batch_input = Array2::from_elem((2, 8), 0.1);
    let batch_output = block.forward(&batch_input);

    // Process each row separately
    let row1_input = batch_input.row(0).to_owned().insert_axis(ndarray::Axis(0));
    let row2_input = batch_input.row(1).to_owned().insert_axis(ndarray::Axis(0));
    let row1_output = block.forward(&row1_input);
    let row2_output = block.forward(&row2_input);

    // Check that both outputs have correct shape and are finite
    assert_eq!(batch_output.dim(), (2, 8));
    assert_eq!(row1_output.dim(), (1, 8));
    assert_eq!(row2_output.dim(), (1, 8));

    assert!(batch_output.iter().all(|x| x.is_finite()));
    assert!(row1_output.iter().all(|x| x.is_finite()));
    assert!(row2_output.iter().all(|x| x.is_finite()));
}

#[test]
fn test_gemma4_block_finite_outputs() {
    let block = make_test_block(LayerType::SlidingAttention);
    let input = Array2::from_elem((3, 8), 0.5);
    let output = block.forward(&input);

    assert!(
        output.iter().all(|x| x.is_finite()),
        "All output values should be finite (no NaN/Inf)"
    );
}
