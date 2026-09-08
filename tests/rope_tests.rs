//! RoPE (Rotary Position Embeddings) Tests
//!
//! TDD tests for the RoPE implementation (SDS-SMOL Phase 1).
//! These tests are written FIRST to drive the implementation.

use approx::assert_relative_eq;
use ndarray::{Array1, Array4};

// Import types that will be implemented
use sds_quantization::rope::{rotate_half, RoPECache, RoPEConfig, RoPEScaling};

// ============================================================================
// Test 1.1: RoPE frequency computation
// ============================================================================

/// Verify that inverse frequencies follow θ_i = theta^(-2i/d)
#[test]
fn test_rope_frequencies() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 8,
        rotary_pairs: 8 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    // θ_i = theta^(-2i/d)
    // For i=0: 10000^(-0/8) = 1.0
    // For i=1: 10000^(-2/8) = 10000^(-0.25) ≈ 0.1
    // For i=2: 10000^(-4/8) = 10000^(-0.5) ≈ 0.01
    // For i=3: 10000^(-6/8) = 10000^(-0.75) ≈ 0.001

    let inv_freq = cache.inv_freq();
    assert_eq!(inv_freq.len(), 4); // dim/2 = 4

    assert_relative_eq!(inv_freq[0], 1.0, epsilon = 1e-5);
    assert!(inv_freq[1] < 1.0, "inv_freq[1] should be less than 1.0");
    assert!(inv_freq[1] > inv_freq[2], "Frequencies should decrease");
    assert!(inv_freq[2] > inv_freq[3], "Frequencies should decrease");
}

/// Verify frequency computation with SmolLM3's theta value
#[test]
fn test_rope_frequencies_smollm3_theta() {
    let config = RoPEConfig {
        theta: 5_000_000.0,
        dim: 128,
        rotary_pairs: 128 / 2,
        max_seq_len: 1024,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let inv_freq = cache.inv_freq();
    assert_eq!(inv_freq.len(), 64); // dim/2 = 64

    // First frequency should be 1.0 (theta^0)
    assert_relative_eq!(inv_freq[0], 1.0, epsilon = 1e-5);

    // Last frequency should be very small: theta^(-126/128) ≈ theta^(-0.984)
    // For theta=5M: 5M^(-0.984) is extremely small
    assert!(inv_freq[63] < 1e-5, "Last frequency should be very small");
}

// ============================================================================
// Test 1.2: RoPE rotation correctness
// ============================================================================

/// Verify rotate_half produces [-x1, x0, -x3, x2, ...] pattern
#[test]
fn test_rope_rotate_half() {
    let x = Array1::from_vec(vec![1.0f32, 2.0, 3.0, 4.0]);
    let rotated = rotate_half(&x);

    // Split rotation: [-x_second | x_first] = [-3, -4, 1, 2]
    assert_eq!(rotated.to_vec(), vec![-3.0, -4.0, 1.0, 2.0]);
}

/// Test rotate_half with larger vector
#[test]
fn test_rope_rotate_half_larger() {
    let x = Array1::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let rotated = rotate_half(&x);

    // Split rotation: [-x_second | x_first] = [-5,-6,-7,-8, 1,2,3,4]
    assert_eq!(
        rotated.to_vec(),
        vec![-5.0, -6.0, -7.0, -8.0, 1.0, 2.0, 3.0, 4.0]
    );
}

/// Test that rotate_half applied twice returns original (with sign flip)
#[test]
fn test_rope_rotate_half_twice() {
    let x = Array1::from_vec(vec![1.0f32, 2.0, 3.0, 4.0]);
    let rotated_once = rotate_half(&x);
    let rotated_twice = rotate_half(&rotated_once);

    // Rotating twice should give -x
    for (orig, double_rot) in x.iter().zip(rotated_twice.iter()) {
        assert_relative_eq!(double_rot, &(-orig), epsilon = 1e-6);
    }
}

// ============================================================================
// Test 1.3: RoPE position invariance (relative position property)
// ============================================================================

/// RoPE(q, pos1) · RoPE(k, pos2) should depend only on (pos1 - pos2)
#[test]
fn test_rope_relative_positions() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    // Create test vectors
    let q = Array1::from_shape_fn(64, |j| (j as f32 + 1.0) * 0.1);
    let k = q.clone();

    // Apply RoPE at positions (0, 5) and (10, 15) - same relative distance of 5
    let q_rot_0 = cache.apply_1d(&q, 0);
    let k_rot_5 = cache.apply_1d(&k, 5);
    let score_05: f32 = q_rot_0.iter().zip(k_rot_5.iter()).map(|(a, b)| a * b).sum();

    let q_rot_10 = cache.apply_1d(&q, 10);
    let k_rot_15 = cache.apply_1d(&k, 15);
    let score_1015: f32 = q_rot_10
        .iter()
        .zip(k_rot_15.iter())
        .map(|(a, b)| a * b)
        .sum();

    // Same relative position (5) should give same score
    assert_relative_eq!(score_05, score_1015, epsilon = 1e-3);
}

/// Test that different relative positions give different scores
#[test]
fn test_rope_different_relative_positions() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let q = Array1::from_shape_fn(64, |j| (j as f32 + 1.0) * 0.1);
    let k = q.clone();

    // Apply RoPE at positions with different relative distances
    let q_rot_0 = cache.apply_1d(&q, 0);
    let k_rot_1 = cache.apply_1d(&k, 1);
    let score_01: f32 = q_rot_0.iter().zip(k_rot_1.iter()).map(|(a, b)| a * b).sum();

    let k_rot_10 = cache.apply_1d(&k, 10);
    let score_010: f32 = q_rot_0
        .iter()
        .zip(k_rot_10.iter())
        .map(|(a, b)| a * b)
        .sum();

    // Different relative positions should give different scores
    assert!((score_01 - score_010).abs() > 0.01);
}

// ============================================================================
// Test 1.4: RoPE output shape preservation
// ============================================================================

/// Test that RoPE preserves tensor shapes
#[test]
fn test_rope_output_shape() {
    let config = RoPEConfig {
        theta: 5_000_000.0,
        dim: 128,
        rotary_pairs: 128 / 2,
        max_seq_len: 1024,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    // Q: [batch, n_heads, seq, d_head]
    let q = Array4::zeros((2, 16, 32, 128));
    // K: [batch, n_kv_heads, seq, d_head] - GQA has fewer KV heads
    let k = Array4::zeros((2, 4, 32, 128));

    let positions: Vec<usize> = (0..32).collect();
    let (q_rot, k_rot) = cache.apply_qk(&q, &k, &positions);

    assert_eq!(q_rot.shape(), &[2, 16, 32, 128]);
    assert_eq!(k_rot.shape(), &[2, 4, 32, 128]);
}

/// Test RoPE with batch=1, single head
#[test]
fn test_rope_output_shape_minimal() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 128,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let q = Array4::zeros((1, 1, 8, 64));
    let k = Array4::zeros((1, 1, 8, 64));

    let positions: Vec<usize> = (0..8).collect();
    let (q_rot, k_rot) = cache.apply_qk(&q, &k, &positions);

    assert_eq!(q_rot.shape(), &[1, 1, 8, 64]);
    assert_eq!(k_rot.shape(), &[1, 1, 8, 64]);
}

// ============================================================================
// Test 1.5: SmolLM3 configuration
// ============================================================================

/// Test SmolLM3 preset configuration
#[test]
fn test_smollm3_rope_theta() {
    let config = RoPEConfig::smollm3();
    assert_eq!(config.theta, 5_000_000.0);
    assert_eq!(config.dim, 128); // d_head for SmolLM3
    assert_eq!(config.max_seq_len, 65536);
}

/// Test default RoPE configuration
#[test]
fn test_rope_default_config() {
    let config = RoPEConfig::default();
    // Default should be reasonable values
    assert!(config.theta > 0.0);
    assert!(config.dim > 0);
    assert!(config.max_seq_len > 0);
    assert!(config.scaling.is_none());
}

// ============================================================================
// Test 1.6: RoPE norm preservation
// ============================================================================

/// RoPE is a rotation, so it should preserve vector norms
#[test]
fn test_rope_preserves_norm() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let x = Array1::from_shape_fn(64, |j| (j as f32 + 1.0) * 0.1);
    let norm_before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();

    let x_rotated = cache.apply_1d(&x, 42);
    let norm_after: f32 = x_rotated.iter().map(|v| v * v).sum::<f32>().sqrt();

    // RoPE should preserve norm
    assert_relative_eq!(norm_before, norm_after, epsilon = 1e-4);
}

/// Test norm preservation at different positions
#[test]
fn test_rope_preserves_norm_various_positions() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 1000,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let x = Array1::from_shape_fn(64, |j| (j as f32 + 1.0) * 0.1);
    let norm_before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();

    for pos in [0, 1, 10, 100, 500, 999] {
        let x_rotated = cache.apply_1d(&x, pos);
        let norm_after: f32 = x_rotated.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm_before - norm_after).abs() < 1e-4,
            "Norm not preserved at position {}: {} vs {}",
            pos,
            norm_before,
            norm_after
        );
    }
}

// ============================================================================
// Test 1.7: RoPE cache precomputation
// ============================================================================

/// Test that cache has correct dimensions
#[test]
fn test_rope_cache_dimensions() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    // cos/sin tables should be [max_seq_len, dim/2]
    assert_eq!(cache.cos_cached().shape(), &[100, 32]);
    assert_eq!(cache.sin_cached().shape(), &[100, 32]);
}

/// Test that cache values are bounded
#[test]
fn test_rope_cache_values_bounded() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    // cos and sin are bounded by [-1, 1]
    for &v in cache.cos_cached().iter() {
        assert!(v >= -1.0 && v <= 1.0, "cos value {} out of bounds", v);
    }
    for &v in cache.sin_cached().iter() {
        assert!(v >= -1.0 && v <= 1.0, "sin value {} out of bounds", v);
    }
}

// ============================================================================
// Test 1.8: RoPE scaling (for extended context)
// ============================================================================

/// Test linear scaling configuration
#[test]
fn test_rope_linear_scaling() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 4096,
        scaling: Some(RoPEScaling::Linear { factor: 2.0 }),
    };

    // Should not panic
    let cache = RoPECache::new(&config);
    assert!(cache.inv_freq().len() > 0);
}

/// Test YARN scaling configuration
#[test]
fn test_rope_yarn_scaling() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 4096,
        scaling: Some(RoPEScaling::Yarn {
            factor: 2.0,
            original_max_len: 2048,
        }),
    };

    // Should not panic
    let cache = RoPECache::new(&config);
    assert!(cache.inv_freq().len() > 0);
}

/// YARN must interpolate frequencies (NTK-by-parts), not just divide positions
#[test]
fn test_rope_yarn_frequency_interpolation() {
    let factor = 4.0;
    let base = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 128,
        scaling: None,
    };
    let yarn = RoPEConfig {
        scaling: Some(RoPEScaling::Yarn {
            factor,
            original_max_len: 2048,
        }),
        ..base.clone()
    };

    let base_cache = RoPECache::new(&base);
    let yarn_cache = RoPECache::new(&yarn);

    let base_freq = base_cache.inv_freq();
    let yarn_freq = yarn_cache.inv_freq();

    // Highest-frequency dim (i=0) rotates many times within the original
    // context → extrapolated, i.e. unchanged
    assert!(
        (yarn_freq[0] - base_freq[0]).abs() / base_freq[0] < 1e-5,
        "high-frequency dims must be unchanged (got {} vs {})",
        yarn_freq[0],
        base_freq[0]
    );

    // Lowest-frequency dim (last) rotates less than once → fully
    // interpolated, i.e. divided by the factor
    let last = base_freq.len() - 1;
    assert!(
        (yarn_freq[last] - base_freq[last] / factor).abs() / (base_freq[last] / factor) < 1e-5,
        "low-frequency dims must be divided by factor (got {} vs {})",
        yarn_freq[last],
        base_freq[last] / factor
    );

    // Attention temperature scales cos/sin: cos(0) entry should equal
    // 0.1*ln(factor) + 1 instead of exactly 1
    let expected_mscale = 0.1 * factor.ln() + 1.0;
    assert!((yarn_cache.cos_cached()[[0, 0]] - expected_mscale).abs() < 1e-5);
}

// ============================================================================
// Test 1.9: Edge cases
// ============================================================================

/// Test RoPE at position 0
#[test]
fn test_rope_position_zero() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let x = Array1::from_shape_fn(64, |j| (j as f32 + 1.0) * 0.1);

    // At position 0, cos(0) = 1, sin(0) = 0
    // So x_rotated should be very close to x
    let x_rotated = cache.apply_1d(&x, 0);

    for (orig, rotated) in x.iter().zip(x_rotated.iter()) {
        assert_relative_eq!(orig, rotated, epsilon = 1e-5);
    }
}

/// Test RoPE with all zeros
#[test]
fn test_rope_zero_input() {
    let config = RoPEConfig {
        theta: 10000.0,
        dim: 64,
        rotary_pairs: 64 / 2,
        max_seq_len: 100,
        scaling: None,
    };
    let cache = RoPECache::new(&config);

    let x = Array1::zeros(64);
    let x_rotated = cache.apply_1d(&x, 42);

    // Zero vector should remain zero after rotation
    for &v in x_rotated.iter() {
        assert_relative_eq!(v, 0.0, epsilon = 1e-10);
    }
}
