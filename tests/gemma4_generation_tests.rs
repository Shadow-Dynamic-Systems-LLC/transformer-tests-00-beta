use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};
use sds_quantization::gemma4::{Gemma4TextConfig, LayerType};
use sds_quantization::gemma4_generate::{
    sample_next_token, Gemma4Model, GenerationConfig, TinyGemma4Model,
};

/// Create a minimal test model for validation
fn make_tiny_model(vocab_size: usize, hidden_size: usize) -> TinyGemma4Model {
    // Create simple identity-like embedding table with some variation
    let mut embed_tokens = Array2::zeros((vocab_size, hidden_size));
    for i in 0..vocab_size.min(hidden_size) {
        embed_tokens[[i, i]] = 1.0;
    }
    // Add some variation to make tokens distinguishable
    for i in 0..vocab_size {
        for j in 0..hidden_size {
            if i != j {
                embed_tokens[[i, j]] =
                    0.1 * (i as f32 + j as f32) / (vocab_size + hidden_size) as f32;
            }
        }
    }

    TinyGemma4Model {
        embed_tokens,
        blocks: vec![], // No transformer blocks for simplicity
        final_norm_weight: Array1::ones(hidden_size),
        vocab_size,
        hidden_size,
        logit_softcap: None,
    }
}

// GenerationConfig tests

#[test]
fn test_generation_config_default() {
    let cfg = GenerationConfig::default();
    assert_eq!(cfg.max_new_tokens, 128);
    assert_abs_diff_eq!(cfg.temperature, 0.0, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 0);
    assert_eq!(cfg.eos_token_id, 1);
    assert_eq!(cfg.seed, 42);
}

fn make_complete_tiny_model(vocab_size: usize, hidden_size: usize) -> Gemma4Model {
    let mut embeddings = Array2::zeros((vocab_size, hidden_size));
    for i in 0..vocab_size.min(hidden_size) {
        embeddings[[i, i]] = 1.0;
    }
    let config = Gemma4TextConfig {
        hidden_size,
        num_hidden_layers: 0,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        num_global_key_value_heads: 1,
        head_dim: hidden_size,
        global_head_dim: hidden_size,
        intermediate_size: hidden_size,
        moe_intermediate_size: hidden_size,
        num_experts: 1,
        top_k_experts: 1,
        sliding_window: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        layer_types: Vec::<LayerType>::new(),
        vocab_size,
        tie_word_embeddings: true,
    };
    Gemma4Model::from_parts(embeddings, vec![], Array1::ones(hidden_size), config).unwrap()
}

#[test]
fn test_complete_model_forward_and_generate() {
    let model = make_complete_tiny_model(8, 8);
    let logits = model.forward(&[2, 3]).unwrap();
    assert_eq!(logits.dim(), (2, 8));
    let generated = model
        .generate(&[2], &GenerationConfig::greedy(2).with_eos(99))
        .unwrap();
    assert_eq!(generated.len(), 3);
}

#[test]
fn test_complete_model_rejects_invalid_tokens() {
    let model = make_complete_tiny_model(4, 4);
    assert!(model.forward(&[]).is_err());
    assert!(model.forward(&[4]).is_err());
}

#[test]
fn test_generation_config_greedy() {
    let cfg = GenerationConfig::greedy(50);
    assert_eq!(cfg.max_new_tokens, 50);
    assert_abs_diff_eq!(cfg.temperature, 0.0, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 0);
    assert_eq!(cfg.eos_token_id, 1);
}

#[test]
fn test_generation_config_builder() {
    let cfg = GenerationConfig::default()
        .with_temperature(0.8)
        .with_top_k(10)
        .with_eos(42);

    assert_abs_diff_eq!(cfg.temperature, 0.8, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 10);
    assert_eq!(cfg.eos_token_id, 42);
}

// sample_next_token tests

#[test]
fn test_sample_greedy_returns_argmax() {
    let logits = Array1::from_vec(vec![1.0, 5.0, 2.0, 0.5]);
    let cfg = GenerationConfig::default(); // temperature = 0.0
    let token = sample_next_token(&logits, &cfg);
    assert_eq!(token, 1); // Index of maximum value (5.0)
}

#[test]
fn test_sample_greedy_deterministic() {
    let logits = Array1::from_vec(vec![1.0, 5.0, 2.0, 0.5]);
    let cfg = GenerationConfig::default(); // temperature = 0.0

    let token1 = sample_next_token(&logits, &cfg);
    let token2 = sample_next_token(&logits, &cfg);
    assert_eq!(token1, token2);
}

#[test]
fn test_sample_temperature_valid_range() {
    let logits = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let cfg = GenerationConfig::default().with_temperature(1.0);

    let token = sample_next_token(&logits, &cfg);
    assert!(token < 5); // Must be in valid range [0, 5)
}

#[test]
fn test_sample_top_k_restricts_to_top() {
    let logits = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.0, 100.0]);
    let cfg = GenerationConfig::default()
        .with_temperature(0.1)
        .with_top_k(1);

    let token = sample_next_token(&logits, &cfg);
    assert_eq!(token, 4); // Only the highest-logit token should be selectable
}

#[test]
fn test_sample_top_k_0_uses_all() {
    let logits = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let cfg = GenerationConfig::default()
        .with_temperature(1.0)
        .with_top_k(0); // Should not crash and use all tokens

    let token = sample_next_token(&logits, &cfg);
    assert!(token < 3); // Must be in valid range
}

// TinyGemma4Model tests

#[test]
fn test_tiny_model_forward_shape() {
    let model = make_tiny_model(10, 8);
    let input_ids = vec![0, 1, 2];

    let logits = model.forward(&input_ids);
    assert_eq!(logits.shape(), &[3, 10]); // [seq_len, vocab_size]
}

#[test]
fn test_tiny_model_forward_single_token() {
    let model = make_tiny_model(5, 4);
    let input_ids = vec![0];

    let logits = model.forward(&input_ids);
    assert_eq!(logits.shape(), &[1, 5]); // [1, vocab_size]
}

#[test]
fn test_tiny_model_logits_finite() {
    let model = make_tiny_model(6, 4);
    let input_ids = vec![0, 1, 2, 3];

    let logits = model.forward(&input_ids);

    // All logits should be finite (not NaN or infinite)
    for logit in logits.iter() {
        assert!(logit.is_finite(), "Logit {} is not finite", logit);
    }
}

#[test]
fn test_tiny_model_generate_length() {
    let model = make_tiny_model(8, 6);
    let input_ids = vec![1, 2];
    let cfg = GenerationConfig::greedy(5);

    let output = model.generate(&input_ids, &cfg);
    assert!(output.len() <= input_ids.len() + 5);
}

#[test]
fn test_tiny_model_generate_includes_input() {
    let model = make_tiny_model(8, 6);
    let input_ids = vec![1, 2, 3];
    let cfg = GenerationConfig::greedy(3);

    let output = model.generate(&input_ids, &cfg);

    // Output should start with the input tokens
    assert!(output.len() >= input_ids.len());
    for (i, &token) in input_ids.iter().enumerate() {
        assert_eq!(
            output[i], token,
            "Output token {} should match input token {}",
            i, token
        );
    }
}

#[test]
fn test_tiny_model_generate_stops_at_eos() {
    let mut model = make_tiny_model(5, 4);

    // Modify embeddings so token 0 produces a hidden state that gives EOS (token 1) highest logit
    // Set token 0's embedding to produce a specific hidden state pattern
    for j in 0..model.hidden_size {
        model.embed_tokens[[0, j]] = if j == 1 { 10.0 } else { -1.0 };
    }
    // Set token 1 (EOS) embedding to have high similarity with the resulting hidden state
    for j in 0..model.hidden_size {
        model.embed_tokens[[1, j]] = if j == 1 { 50.0 } else { 0.0 };
    }

    let input_ids = vec![0]; // Token that should produce EOS
    let cfg = GenerationConfig::greedy(100).with_eos(1);

    let output = model.generate(&input_ids, &cfg);

    // Should stop early due to EOS, not generate 100 tokens
    assert!(output.len() < input_ids.len() + 100);

    // Should contain the EOS token
    assert!(output.contains(&1), "Output should contain EOS token");
}

#[test]
fn test_tiny_model_generate_deterministic() {
    let model = make_tiny_model(8, 6);
    let input_ids = vec![1, 2];
    let cfg = GenerationConfig::greedy(5); // temperature = 0.0

    let output1 = model.generate(&input_ids, &cfg);
    let output2 = model.generate(&input_ids, &cfg);

    assert_eq!(
        output1, output2,
        "Greedy generation should be deterministic"
    );
}

#[test]
fn test_tiny_model_logit_softcap() {
    let mut model = make_tiny_model(5, 4);
    model.logit_softcap = Some(30.0);

    // Create large embedding values to generate large pre-cap logits
    for i in 0..model.vocab_size {
        for j in 0..model.hidden_size {
            model.embed_tokens[[i, j]] = 50.0 * (i as f32 + 1.0);
        }
    }

    let input_ids = vec![0, 1];
    let logits = model.forward(&input_ids);

    // All logits should be within the softcap range (-30.0, 30.0)
    for logit in logits.iter() {
        assert!(
            *logit > -30.0 && *logit < 30.0,
            "Logit {} is outside softcap range (-30.0, 30.0)",
            logit
        );
    }
}

#[test]
fn test_tiny_model_accessors() {
    let vocab_size = 12;
    let hidden_size = 8;
    let model = make_tiny_model(vocab_size, hidden_size);

    assert_eq!(model.vocab_size(), vocab_size);
    assert_eq!(model.hidden_size(), hidden_size);
}

#[test]
fn test_tiny_model_no_blocks_identity_path() {
    let model = make_tiny_model(6, 4);

    // Test with two different input tokens
    let logits1 = model.forward(&[0]);
    let logits2 = model.forward(&[1]);

    // Logit vectors should differ for different input tokens
    let mut differs = false;
    for i in 0..model.vocab_size {
        if (logits1[[0, i]] - logits2[[0, i]]).abs() > 1e-6 {
            differs = true;
            break;
        }
    }

    assert!(
        differs,
        "Different input tokens should produce different logit vectors"
    );
}
