use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};
use sds_quantization::gemma4::{
    Gemma4Activation, Gemma4Loader, Gemma4RopeConfig, Gemma4TextConfig, LayerType,
};
use sds_quantization::gemma4_generate::{
    load_recommended_generation_config, sample_next_token, Gemma4Model, GenerationConfig,
    TinyGemma4Model,
};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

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

fn load_downloaded_gemma4_model() -> Gemma4Model {
    let model_dir = Path::new("experiments/gemma-4-E2B-it");
    assert!(
        model_dir.join("model.safetensors").exists() && model_dir.join("config.json").exists(),
        "missing local Gemma 4 checkpoint files in experiments/gemma-4-E2B-it"
    );
    Gemma4Model::from_dir(model_dir).expect("load Gemma 4 checkpoint")
}

// Reference baselines captured from Hugging Face Transformers (transformers
// 5.9.0, `modeling_gemma4.py`) on `google/gemma-4-E2B-it` with
// `torch_dtype=torch.float32`. The Rust forward pass matches these to ~4
// decimals across the full top-10 (logits and token IDs) for both prompts.
const GEMMA4_REFERENCE_INPUT_IDS: [u32; 3] = [2, 3, 4];
const GEMMA4_REFERENCE_TOP1_TOKEN: usize = 106;
const GEMMA4_REFERENCE_TOP1_LOGIT: f32 = 20.527_086;
const GEMMA4_REFERENCE_CONTINUATION_1: [u32; 1] = [106];
const GEMMA4_REFERENCE_CONTINUATION_2: [u32; 2] = [106, 106];
const GEMMA4_REFERENCE_TOP10: [usize; 10] =
    [106, 107, 108, 100, 4, 236743, 1, 236761, 236782, 12218];
// Alternate prompt [5, 6, 7] — HF float32 greedy repeats the prompt
// (`[5, 6, 7] -> 5, 6, 7`), top1 = 5 @ logit 8.4156.
const GEMMA4_REFERENCE_INPUT_IDS_ALT: [u32; 3] = [5, 6, 7];
const GEMMA4_REFERENCE_TOP1_TOKEN_ALT: usize = 5;
const GEMMA4_REFERENCE_CONTINUATION_ALT: [u32; 3] = [5, 6, 7];
const GEMMA4_REFERENCE_TOP10_ALT: [usize; 10] = [
    5, 119181, 197236, 10660, 76002, 193819, 159102, 194184, 234358, 237088,
];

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
        hidden_size_per_layer_input: hidden_size,
        vocab_size_per_layer_input: vocab_size,
        num_experts: 1,
        top_k_experts: 1,
        enable_moe_block: false,
        attention_k_eq_v: false,
        hidden_activation: Gemma4Activation::Silu,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
        final_logit_softcap: None,
        sliding_window: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        sliding_rope: Gemma4RopeConfig::new(10000.0, 1.0),
        full_rope: Gemma4RopeConfig::full_default(),
        layer_types: Vec::<LayerType>::new(),
        vocab_size,
        tie_word_embeddings: true,
    };
    Gemma4Model::from_parts(embeddings, vec![], Array1::ones(hidden_size), config).unwrap()
}

#[test]
fn test_complete_model_from_parts_applies_config_logit_softcap() {
    let vocab_size = 4;
    let hidden_size = 1;
    let mut embeddings = Array2::zeros((vocab_size, hidden_size));
    embeddings[[0, 0]] = 1.5;
    embeddings[[1, 0]] = 2.0;
    embeddings[[2, 0]] = 0.5;
    embeddings[[3, 0]] = -2.0;
    let final_logit_softcap = 1.0;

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
        hidden_size_per_layer_input: hidden_size,
        vocab_size_per_layer_input: vocab_size,
        num_experts: 1,
        top_k_experts: 1,
        enable_moe_block: false,
        attention_k_eq_v: false,
        hidden_activation: Gemma4Activation::Silu,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
        final_logit_softcap: Some(final_logit_softcap),
        sliding_window: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_rope: Gemma4RopeConfig::new(10_000.0, 1.0),
        full_rope: Gemma4RopeConfig::full_default(),
        layer_types: Vec::<LayerType>::new(),
        vocab_size,
        tie_word_embeddings: true,
    };

    let model = Gemma4Model::from_parts(
        embeddings.clone(),
        vec![],
        Array1::ones(hidden_size),
        config,
    )
    .unwrap();

    let logits = model.forward(&[0]).unwrap();
    assert_eq!(logits.shape(), &[1, vocab_size]);

    // hidden_size == 1: the final RMSNorm maps the scaled embedding to exactly
    // 1.0, so pre-softcap logits equal the tied embedding column.
    let expected = Array1::from_vec(
        [1.5, 2.0, 0.5, -2.0]
            .iter()
            .map(|v| final_logit_softcap * (v / final_logit_softcap).tanh())
            .collect(),
    );
    for (idx, value) in expected.iter().enumerate() {
        assert_abs_diff_eq!(logits[[0, idx]], *value, epsilon = 1e-6);
    }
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

#[test]
fn test_recommended_generation_config_falls_back_when_missing() {
    let model_dir = tempdir().unwrap();
    let cfg = load_recommended_generation_config(model_dir.path(), 17);
    assert_eq!(cfg.max_new_tokens, 17);
    assert_abs_diff_eq!(cfg.temperature, 0.0, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 0);
    assert_eq!(cfg.eos_token_id, 1);
}

#[test]
fn test_recommended_generation_config_uses_generation_json() {
    let model_dir = tempdir().unwrap();
    let config_path = model_dir.path().join("generation_config.json");
    fs::write(
        &config_path,
        r#"{"do_sample":true,"temperature":1.0,"top_k":64,"eos_token_id":[1,106,50]}"#,
    )
    .unwrap();

    let cfg = load_recommended_generation_config(model_dir.path(), 32);
    assert_eq!(cfg.max_new_tokens, 32);
    assert_abs_diff_eq!(cfg.temperature, 1.0, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 64);
    assert_eq!(cfg.eos_token_id, 1);
}

#[test]
fn test_recommended_generation_config_respects_do_sample_false() {
    let model_dir = tempdir().unwrap();
    let config_path = model_dir.path().join("generation_config.json");
    fs::write(
        &config_path,
        r#"{"do_sample":false,"temperature":1.0,"top_k":128,"eos_token_id":99}"#,
    )
    .unwrap();

    let cfg = load_recommended_generation_config(model_dir.path(), 8);
    assert_abs_diff_eq!(cfg.temperature, 0.0, epsilon = 1e-6);
    assert_eq!(cfg.top_k, 128);
    assert_eq!(cfg.eos_token_id, 99);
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

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_forward_and_generate() {
    let model = load_downloaded_gemma4_model();
    let cfg = model.config().clone();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    assert_eq!(logits.shape(), &[input_ids.len(), cfg.vocab_size]);
    assert!(logits.iter().all(|value| value.is_finite()));

    let generated = model
        .generate(&input_ids, &GenerationConfig::greedy(2))
        .expect("run generation");
    assert!(generated.len() >= input_ids.len() + 1);
    assert!(generated
        .iter()
        .all(|token| (*token as usize) < cfg.vocab_size));
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_top10_tokens() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    let mut pairs: Vec<(usize, f32)> = logits
        .row(logits.nrows() - 1)
        .iter()
        .enumerate()
        .map(|(idx, &value)| (idx, value))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top10: Vec<_> = pairs.into_iter().take(10).map(|(idx, _)| idx).collect();
    assert_eq!(top10.as_slice(), GEMMA4_REFERENCE_TOP10.as_ref());
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_top1_token() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    let top_idx = logits
        .row(logits.nrows() - 1)
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    assert_eq!(
        top_idx, GEMMA4_REFERENCE_TOP1_TOKEN,
        "expected top token to match Gemma4 reference snapshot"
    );
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_top1_logit() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    let top1_logit = logits
        .row(logits.nrows() - 1)
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    assert_abs_diff_eq!(top1_logit, GEMMA4_REFERENCE_TOP1_LOGIT, epsilon = 1e-3);
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_continuation_token() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let generated = model
        .generate(&input_ids, &GenerationConfig::greedy(1))
        .expect("run generation");
    assert_eq!(
        generated.last().copied(),
        Some(GEMMA4_REFERENCE_CONTINUATION_1[0]),
        "next token should match snapshot"
    );
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_top10_tokens_alt() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS_ALT.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    let mut pairs: Vec<(usize, f32)> = logits
        .row(logits.nrows() - 1)
        .iter()
        .enumerate()
        .map(|(idx, &value)| (idx, value))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top10: Vec<_> = pairs.into_iter().take(10).map(|(idx, _)| idx).collect();
    assert_eq!(top10.as_slice(), GEMMA4_REFERENCE_TOP10_ALT.as_ref());
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_top1_token_alt() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS_ALT.to_vec();

    let logits = model.forward(&input_ids).expect("run forward");
    let top_idx = logits
        .row(logits.nrows() - 1)
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    assert_eq!(
        top_idx, GEMMA4_REFERENCE_TOP1_TOKEN_ALT,
        "expected top token for alternate prompt to match Gemma4 reference snapshot"
    );
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_continuation_alt() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS_ALT.to_vec();

    let generated = model
        .generate(&input_ids, &GenerationConfig::greedy(3))
        .expect("run generation");
    assert_eq!(
        generated.get(input_ids.len()..),
        Some(GEMMA4_REFERENCE_CONTINUATION_ALT.as_ref()),
        "alternate continuation should match HF greedy baseline"
    );
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_reference_two_token_continuation() {
    let model = load_downloaded_gemma4_model();
    let input_ids = GEMMA4_REFERENCE_INPUT_IDS.to_vec();

    let generated = model
        .generate(&input_ids, &GenerationConfig::greedy(2))
        .expect("run generation");
    assert_eq!(
        generated.get(input_ids.len()..),
        Some(GEMMA4_REFERENCE_CONTINUATION_2.as_ref()),
        "first two continuation tokens should match HF greedy baseline"
    );
}

#[test]
#[ignore = "requires local Gemma 4 checkpoint at experiments/gemma-4-E2B-it"]
fn test_downloaded_gemma4_checkpoint_matryoshka_mlp_widths() {
    let model_dir = Path::new("experiments/gemma-4-E2B-it");
    assert!(
        model_dir.join("model.safetensors").exists() && model_dir.join("config.json").exists(),
        "missing local Gemma 4 checkpoint files in experiments/gemma-4-E2B-it"
    );

    let loader = Gemma4Loader::open(model_dir).expect("open Gemma 4 checkpoint");
    let cfg = &loader.config.text_config;

    let first_shared = cfg.first_kv_shared_layer_idx();
    assert!(cfg.use_double_wide_mlp);
    assert!(cfg.hidden_size_per_layer_input <= cfg.hidden_size);
    assert!(cfg.vocab_size_per_layer_input <= cfg.vocab_size);
    assert_eq!(cfg.mlp_intermediate_size(0), cfg.intermediate_size);
    assert!(first_shared > 0 && first_shared < cfg.num_hidden_layers);
    assert!(cfg.is_kv_shared_layer(first_shared));
    assert_eq!(
        cfg.mlp_intermediate_size(first_shared),
        cfg.intermediate_size * 2
    );

    let non_shared_layer_idx = first_shared.saturating_sub(1);
    let full_layer_idx = cfg
        .layer_types
        .iter()
        .position(|layer_type| matches!(layer_type, LayerType::FullAttention))
        .expect("at least one full-attention layer");

    let non_shared = loader
        .load_layer(non_shared_layer_idx)
        .expect("load non-shared layer");
    let full_layer = loader
        .load_layer(full_layer_idx)
        .expect("load full-attention layer");
    let shared_layer = loader
        .load_layer(first_shared)
        .expect("load kv-shared layer");

    assert_eq!(
        non_shared.mlp_gate.dim().0,
        cfg.mlp_intermediate_size(non_shared_layer_idx),
        "non-shared dense block should use base intermediate_size"
    );
    assert_eq!(
        shared_layer.mlp_gate.dim().0,
        cfg.mlp_intermediate_size(first_shared),
        "shared dense block should use doubled intermediate_size when enabled"
    );

    let (full_heads, full_kv_heads, full_head_dim) = cfg.attention_dims(LayerType::FullAttention);
    assert_eq!(
        full_layer.k_proj.dim(),
        (full_kv_heads * full_head_dim, cfg.hidden_size)
    );
    assert_eq!(
        full_layer.q_proj.dim(),
        (full_heads * full_head_dim, cfg.hidden_size)
    );
    assert_eq!(
        full_layer.o_proj.dim(),
        (cfg.hidden_size, full_heads * full_head_dim)
    );
    assert!(if cfg.attention_k_eq_v {
        full_layer.v_proj.is_none()
    } else {
        full_layer.v_proj.is_some()
    });
}
