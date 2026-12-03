//! Integration tests for sliding window attention and QKNorm features
//!
//! Tests the sliding window attention mechanism for Gemma 4 support:
//! - Sliding window: local causal attention with configurable window size
//! - QKNorm: per-head L2 normalization of Q and K vectors

use ndarray::{Array1, Array2};
use approx::assert_abs_diff_eq;
use sds_quantization::attention::{TernaryAttention, TernaryAttentionConfig, QKNorm};
use sds_quantization::layers::TernaryMethod;

/// Create a test TernaryAttention with small dimensions
fn create_test_attention() -> TernaryAttention {
    let d_model = 16;
    let n_heads = 2;
    let n_kv_heads = 2;
    let config = TernaryAttentionConfig::new(d_model, n_heads)
        .with_kv_heads(n_kv_heads)
        .with_method(TernaryMethod::TernaryA);

    // Create small test weights
    let q_weights = Array2::ones((d_model, d_model)) * 0.1;
    let k_weights = Array2::ones((d_model, n_kv_heads * (d_model / n_heads))) * 0.2;
    let v_weights = Array2::ones((d_model, n_kv_heads * (d_model / n_heads))) * 0.3;
    let o_weights = Array2::ones((d_model, d_model)) * 0.4;

    TernaryAttention::new_gqa(q_weights, k_weights, v_weights, o_weights, config)
}

/// Create test input with shape [batch * seq, d_model]
fn create_test_input(batch_size: usize, seq_len: usize, d_model: usize) -> Array2<f32> {
    let mut input = Array2::zeros((batch_size * seq_len, d_model));
    for i in 0..(batch_size * seq_len) {
        for j in 0..d_model {
            input[[i, j]] = (i as f32 * 0.1) + (j as f32 * 0.01);
        }
    }
    input
}

// ============================================================================
// Sliding Window Tests
// ============================================================================

#[test]
fn test_sliding_window_builder() {
    let attn = create_test_attention()
        .with_sliding_window(512);

    assert_eq!(attn.sliding_window(), Some(512));
}

#[test]
fn test_no_sliding_window_default() {
    let attn = create_test_attention();
    assert_eq!(attn.sliding_window(), None);
}

#[test]
fn test_sliding_window_mask_shape() {
    let attn = create_test_attention()
        .with_sliding_window(2);

    let batch_size = 1;
    let seq_len = 5;
    let d_model = 16;
    let input = create_test_input(batch_size, seq_len, d_model);

    let output = attn.forward(&input, batch_size, seq_len);

    // Verify output shape is [batch * seq, d_model]
    assert_eq!(output.shape(), &[5, 16]);
}

#[test]
fn test_sliding_window_restricts_attention() {
    let batch_size = 1;
    let seq_len = 3;
    let d_model = 16;

    // Create two identical attention layers
    let attn_windowed = create_test_attention()
        .with_sliding_window(1); // Only self-attention allowed

    let attn_global = create_test_attention();

    let input = create_test_input(batch_size, seq_len, d_model);

    // Run both on same input
    let output_windowed = attn_windowed.forward(&input, batch_size, seq_len);
    let output_global = attn_global.forward(&input, batch_size, seq_len);

    // With window=1, token 2 cannot attend to token 0
    // So outputs must differ
    let mut differs = false;
    for i in 0..output_windowed.len() {
        if (output_windowed[[i / d_model, i % d_model]] - output_global[[i / d_model, i % d_model]]).abs() > 1e-4 {
            differs = true;
            break;
        }
    }
    assert!(differs, "Sliding window should change attention output");
}

#[test]
fn test_sliding_window_full_window_matches_causal() {
    let batch_size = 1;
    let seq_len = 4;
    let d_model = 16;

    // Create attention with window that covers full sequence
    let attn_windowed = create_test_attention()
        .with_sliding_window(seq_len);

    let attn_global = create_test_attention();

    let input = create_test_input(batch_size, seq_len, d_model);

    let output_windowed = attn_windowed.forward_causal(&input, batch_size, seq_len);
    let output_global = attn_global.forward_causal(&input, batch_size, seq_len);

    // Should be approximately equal when window covers entire sequence
    for i in 0..seq_len {
        for j in 0..d_model {
            assert_abs_diff_eq!(
                output_windowed[[i, j]],
                output_global[[i, j]],
                epsilon = 1e-4
            );
        }
    }
}

#[test]
fn test_sliding_window_single_token() {
    let attn = create_test_attention()
        .with_sliding_window(10); // Any window size

    let batch_size = 1;
    let seq_len = 1;
    let d_model = 16;
    let input = create_test_input(batch_size, seq_len, d_model);

    let output = attn.forward(&input, batch_size, seq_len);

    // Should succeed and return correct shape
    assert_eq!(output.shape(), &[1, d_model]);
}

// ============================================================================
// QKNorm Tests
// ============================================================================

#[test]
fn test_qk_norm_identity_weight() {
    let head_dim = 4;
    let q_weight = Array1::ones(head_dim);
    let k_weight = Array1::ones(head_dim);
    let eps = 1e-6;

    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let input_head = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    let output = qk_norm.norm_q(&input_head);

    // Manual RMS norm calculation: output = x / sqrt(mean(x^2) + eps)
    let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) / 4.0; // 7.5
    let rms = (mean_sq + eps).sqrt(); // sqrt(7.5 + 1e-6)
    let expected = Array1::from_vec(vec![1.0/rms, 2.0/rms, 3.0/rms, 4.0/rms]);

    for i in 0..head_dim {
        assert_abs_diff_eq!(output[i], expected[i], epsilon = 1e-5);
    }
}

#[test]
fn test_qk_norm_zero_weight() {
    let head_dim = 4;
    let q_weight = Array1::zeros(head_dim);
    let k_weight = Array1::ones(head_dim);
    let eps = 1e-6;

    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let input_head = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    let output = qk_norm.norm_q(&input_head);

    // With zero weight, output should be all zeros
    let expected = Array1::zeros(head_dim);
    for i in 0..head_dim {
        assert_abs_diff_eq!(output[i], expected[i], epsilon = 1e-5);
    }
}

#[test]
fn test_qk_norm_output_shape() {
    let head_dim = 8;
    let q_weight = Array1::ones(head_dim);
    let k_weight = Array1::ones(head_dim);
    let eps = 1e-6;

    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let input_head = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let output = qk_norm.norm_q(&input_head);

    assert_eq!(output.len(), head_dim);
}

#[test]
fn test_qk_norm_different_q_k_weights() {
    let head_dim = 4;
    let q_weight = Array1::ones(head_dim);
    let k_weight = Array1::from_elem(head_dim, 2.0);
    let eps = 1e-6;

    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let input_head = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    let q_output = qk_norm.norm_q(&input_head);
    let k_output = qk_norm.norm_k(&input_head);

    // k_output should be 2x q_output element-wise (due to weight difference)
    for i in 0..head_dim {
        assert_abs_diff_eq!(k_output[i], 2.0 * q_output[i], epsilon = 1e-5);
    }
}

#[test]
fn test_attention_with_qk_norm_shape() {
    let head_dim = 8;
    let q_weight = Array1::ones(head_dim);
    let k_weight = Array1::ones(head_dim);
    let eps = 1e-6;
    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let attn = create_test_attention()
        .with_qk_norm(qk_norm);

    let batch_size = 1;
    let seq_len = 2;
    let d_model = 16;
    let input = create_test_input(batch_size, seq_len, d_model);

    let output = attn.forward(&input, batch_size, seq_len);

    // Verify output shape is [batch * seq, d_model]
    assert_eq!(output.shape(), &[2, d_model]);

    // Verify qk_norm is set
    assert!(attn.qk_norm().is_some());
}

#[test]
fn test_attention_qk_norm_changes_output() {
    let batch_size = 1;
    let seq_len = 2;
    let d_model = 16;

    // Create attention without QKNorm
    let attn_no_norm = create_test_attention();

    // Create attention with non-trivial QKNorm (weight != 1.0)
    let head_dim = d_model / 2; // d_head = d_model / n_heads = 16 / 2 = 8
    let q_weight = Array1::from_elem(head_dim, 0.5);
    let k_weight = Array1::from_elem(head_dim, 1.5);
    let eps = 1e-6;
    let qk_norm = QKNorm::new(q_weight, k_weight, eps);

    let attn_with_norm = create_test_attention()
        .with_qk_norm(qk_norm);

    let input = create_test_input(batch_size, seq_len, d_model);

    let output_no_norm = attn_no_norm.forward(&input, batch_size, seq_len);
    let output_with_norm = attn_with_norm.forward(&input, batch_size, seq_len);

    // Outputs must differ when QKNorm is applied with non-trivial weights
    let mut differs = false;
    for i in 0..seq_len {
        for j in 0..d_model {
            if (output_no_norm[[i, j]] - output_with_norm[[i, j]]).abs() > 1e-4 {
                differs = true;
                break;
            }
        }
        if differs { break; }
    }
    assert!(differs, "QKNorm should change attention output");
}