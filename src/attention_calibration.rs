//! Attention-Specific Calibration
//!
//! Extends the base SDS calibration system with attention-specific features:
//! - Per-head alpha calibration for Q, K, V projections
//! - Score statistics collection for validation
//! - QTC v2.0 format with attention calibration data
//!
//! Per SDS-CAL and SDS-ATTN specifications, attention layers benefit from
//! per-head calibration because different heads may have different activation
//! and weight distributions.

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::attention::{AttentionConfig, reshape_for_attention};

// ============================================================================
// Attention-Specific Calibration Strategy
// ============================================================================

/// Calibration strategy for attention-specific alpha optimization
#[derive(Debug, Clone)]
pub enum AttentionCalibrationStrategy {
    /// Fixed alpha for all heads
    FixedAlpha(f32),
    /// Optimize via grid search to minimize MSE
    MinMSE { bits: u8, alpha_steps: usize },
    /// Use A/B ratio thresholds (from vector alpha research)
    RatioThreshold,
}

// ============================================================================
// Statistics Types
// ============================================================================

/// Per-head statistics for calibration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadStatistics {
    /// Maximum absolute activation value for this head
    pub activation_max: f32,
    /// Maximum absolute weight value for this head
    pub weight_max: f32,
    /// Mean absolute activation
    pub activation_mean: f32,
    /// Mean absolute weight
    pub weight_mean: f32,
    /// A/B ratio
    pub ratio: f32,
}

impl HeadStatistics {
    /// Create new head statistics
    pub fn new(activation_max: f32, weight_max: f32, activation_mean: f32, weight_mean: f32) -> Self {
        Self {
            activation_max,
            weight_max,
            activation_mean,
            weight_mean,
            ratio: activation_max / weight_max.max(1e-10),
        }
    }
}

// ============================================================================
// Calibration Structs
// ============================================================================

/// Complete calibration data for an attention layer
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionCalibration {
    /// Layer name/identifier
    pub layer_name: String,
    /// Q projection calibration
    pub q_calibration: AttentionProjectionCalibration,
    /// K projection calibration
    pub k_calibration: AttentionProjectionCalibration,
    /// V projection calibration
    pub v_calibration: AttentionProjectionCalibration,
    /// Recommended bit-width for Q/K
    pub recommended_bits_qk: u8,
    /// Recommended bit-width for V
    pub recommended_bits_v: u8,
    /// Score statistics from calibration run
    pub score_stats: Option<ScoreStatistics>,
}

/// Per-head calibration for a single projection (Q, K, or V)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionProjectionCalibration {
    /// Alpha value per head [n_heads]
    pub alpha_per_head: Vec<f32>,
    /// Statistics per head [n_heads]
    pub stats_per_head: Vec<HeadStatistics>,
    /// Number of attention heads
    pub n_heads: usize,
    /// Dimension per head
    pub d_head: usize,
}

impl AttentionProjectionCalibration {
    /// Create new calibration with given parameters
    pub fn new(
        alpha_per_head: Vec<f32>,
        stats_per_head: Vec<HeadStatistics>,
        n_heads: usize,
        d_head: usize,
    ) -> Self {
        assert_eq!(alpha_per_head.len(), n_heads);
        assert_eq!(stats_per_head.len(), n_heads);
        Self {
            alpha_per_head,
            stats_per_head,
            n_heads,
            d_head,
        }
    }

    /// Get alpha as ndarray
    pub fn alpha_array(&self) -> Array1<f32> {
        Array1::from_vec(self.alpha_per_head.clone())
    }

    /// Average alpha across heads
    pub fn mean_alpha(&self) -> f32 {
        self.alpha_per_head.iter().sum::<f32>() / self.n_heads as f32
    }

    /// Standard deviation of alpha across heads
    pub fn std_alpha(&self) -> f32 {
        let mean = self.mean_alpha();
        let variance = self.alpha_per_head.iter()
            .map(|a| (a - mean).powi(2))
            .sum::<f32>() / self.n_heads as f32;
        variance.sqrt()
    }
}

/// Statistics about attention scores during calibration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreStatistics {
    /// Maximum absolute score value observed
    pub max_abs_score: f32,
    /// Mean absolute score value
    pub mean_abs_score: f32,
    /// Variance of scores
    pub score_variance: f32,
    /// Number of samples used for statistics
    pub sample_count: usize,
    /// Min score observed
    pub min_score: f32,
    /// Max score observed
    pub max_score: f32,
}

impl ScoreStatistics {
    /// Create empty statistics
    pub fn empty() -> Self {
        Self {
            max_abs_score: 0.0,
            mean_abs_score: 0.0,
            score_variance: 0.0,
            sample_count: 0,
            min_score: f32::INFINITY,
            max_score: f32::NEG_INFINITY,
        }
    }
}

// ============================================================================
// Calibration Functions
// ============================================================================

/// Calibrate a full attention layer with per-head alpha
///
/// # Arguments
/// * `hidden_states` - Sample activations [batch * seq, d_model]
/// * `q_weights` - Q projection weights [d_model, d_model]
/// * `k_weights` - K projection weights [d_model, d_model]
/// * `v_weights` - V projection weights [d_model, d_model]
/// * `config` - Attention configuration
/// * `layer_name` - Name/identifier for this layer
/// * `strategy` - Calibration strategy
///
/// # Returns
/// Complete attention calibration data
pub fn calibrate_attention(
    hidden_states: &Array2<f32>,
    q_weights: &Array2<f32>,
    k_weights: &Array2<f32>,
    v_weights: &Array2<f32>,
    config: &AttentionConfig,
    layer_name: String,
    strategy: AttentionCalibrationStrategy,
) -> AttentionCalibration {
    let n_heads = config.n_heads;
    let d_head = config.d_head;
    let d_model = config.d_model;

    // Compute projections
    let q_proj = hidden_states.dot(q_weights);
    let k_proj = hidden_states.dot(k_weights);
    let v_proj = hidden_states.dot(v_weights);

    // Calibrate each projection per-head
    let q_calibration = calibrate_projection_per_head(
        &q_proj, q_weights, n_heads, d_head, &strategy,
    );
    let k_calibration = calibrate_projection_per_head(
        &k_proj, k_weights, n_heads, d_head, &strategy,
    );
    let v_calibration = calibrate_projection_per_head(
        &v_proj, v_weights, n_heads, d_head, &strategy,
    );

    // Compute score statistics if we have enough samples
    let score_stats = if hidden_states.nrows() >= d_model {
        let batch_size = 1;
        let seq_len = hidden_states.nrows();
        Some(collect_score_statistics(&q_proj, &k_proj, batch_size, seq_len, n_heads, d_head))
    } else {
        None
    };

    // Determine recommended bit-widths based on statistics
    let (recommended_bits_qk, recommended_bits_v) = recommend_bits(&q_calibration, &k_calibration, &v_calibration);

    AttentionCalibration {
        layer_name,
        q_calibration,
        k_calibration,
        v_calibration,
        recommended_bits_qk,
        recommended_bits_v,
        score_stats,
    }
}

/// Calibrate a projection with per-head granularity
fn calibrate_projection_per_head(
    projections: &Array2<f32>,
    weights: &Array2<f32>,
    n_heads: usize,
    d_head: usize,
    strategy: &AttentionCalibrationStrategy,
) -> AttentionProjectionCalibration {
    let mut alpha_per_head = Vec::with_capacity(n_heads);
    let mut stats_per_head = Vec::with_capacity(n_heads);

    for h in 0..n_heads {
        let start_col = h * d_head;
        let end_col = (h + 1) * d_head;

        // Extract head-specific weights and projections
        let head_weights = weights.slice(ndarray::s![.., start_col..end_col]);
        let head_projections = projections.slice(ndarray::s![.., start_col..end_col]);

        // Compute statistics for this head
        let act_max = head_projections.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let act_mean = head_projections.iter().map(|x| x.abs()).sum::<f32>() / head_projections.len() as f32;
        let weight_max = head_weights.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let weight_mean = head_weights.iter().map(|x| x.abs()).sum::<f32>() / head_weights.len() as f32;

        let head_stats = HeadStatistics::new(act_max, weight_max, act_mean, weight_mean);

        // Determine optimal alpha for this head
        let alpha = compute_optimal_alpha_for_head(act_max, weight_max, strategy);

        alpha_per_head.push(alpha);
        stats_per_head.push(head_stats);
    }

    AttentionProjectionCalibration::new(alpha_per_head, stats_per_head, n_heads, d_head)
}

/// Compute optimal alpha for a single head based on strategy
fn compute_optimal_alpha_for_head(
    a: f32,
    b: f32,
    strategy: &AttentionCalibrationStrategy,
) -> f32 {
    match strategy {
        AttentionCalibrationStrategy::FixedAlpha(alpha) => *alpha,
        AttentionCalibrationStrategy::MinMSE { bits, alpha_steps } => {
            find_optimal_alpha_mse(a, b, *bits, *alpha_steps)
        }
        AttentionCalibrationStrategy::RatioThreshold => {
            // From vector alpha findings: use ratio to determine alpha
            let ratio = a / b.max(1e-10);
            if ratio < 0.5 {
                0.17  // Low ratio: more activation-heavy scaling
            } else if ratio < 1.0 {
                0.56  // Medium ratio: balanced
            } else {
                0.0   // High ratio: weight-heavy scaling
            }
        }
    }
}

/// Find optimal alpha via grid search to minimize MSE
fn find_optimal_alpha_mse(a: f32, b: f32, bits: u8, steps: usize) -> f32 {
    let q_max = ((1i32 << (bits - 1)) - 1) as f32;
    let mut best_alpha = 0.5;
    let mut best_score = f32::INFINITY;

    for i in 0..=steps {
        let alpha = i as f32 / steps as f32;

        // Compute scale using SQ-Split formula
        let scale = a.powf(alpha) / b.powf(1.0 - alpha);

        // Compute scaled maxima
        let x_scaled_max = a / scale;
        let w_scaled_max = b * scale;

        // Check if both fit in quantization range
        if x_scaled_max <= q_max && w_scaled_max <= q_max {
            // Estimate MSE based on how much headroom we have
            let utilization_x = x_scaled_max / q_max;
            let utilization_w = w_scaled_max / q_max;

            // Penalize low utilization (wasted bits)
            let score = (1.0 - utilization_x).powi(2) + (1.0 - utilization_w).powi(2);

            if score < best_score {
                best_score = score;
                best_alpha = alpha;
            }
        }
    }

    best_alpha
}

/// Collect score statistics from Q and K projections
pub fn collect_score_statistics(
    q_proj: &Array2<f32>,
    k_proj: &Array2<f32>,
    batch_size: usize,
    seq_len: usize,
    n_heads: usize,
    d_head: usize,
) -> ScoreStatistics {
    let q = reshape_for_attention(q_proj, batch_size, seq_len, n_heads, d_head);
    let k = reshape_for_attention(k_proj, batch_size, seq_len, n_heads, d_head);

    let softmax_scale = 1.0 / (d_head as f32).sqrt();

    let mut sum_abs = 0.0f32;
    let mut sum_sq = 0.0f32;
    let mut max_abs = 0.0f32;
    let mut min_score = f32::INFINITY;
    let mut max_score = f32::NEG_INFINITY;
    let mut count = 0usize;

    for b in 0..batch_size {
        for h in 0..n_heads {
            for i in 0..seq_len {
                for j in 0..seq_len {
                    let mut dot = 0.0f32;
                    for d in 0..d_head {
                        dot += q[[b, h, i, d]] * k[[b, h, j, d]];
                    }
                    let score = dot * softmax_scale;

                    sum_abs += score.abs();
                    sum_sq += score * score;
                    max_abs = max_abs.max(score.abs());
                    min_score = min_score.min(score);
                    max_score = max_score.max(score);
                    count += 1;
                }
            }
        }
    }

    let mean_abs = sum_abs / count as f32;
    let mean_sq = sum_sq / count as f32;
    let variance = mean_sq - (mean_abs * mean_abs);

    ScoreStatistics {
        max_abs_score: max_abs,
        mean_abs_score: mean_abs,
        score_variance: variance.max(0.0),
        sample_count: count,
        min_score,
        max_score,
    }
}

/// Recommend bit-widths based on calibration statistics
fn recommend_bits(
    q_cal: &AttentionProjectionCalibration,
    k_cal: &AttentionProjectionCalibration,
    v_cal: &AttentionProjectionCalibration,
) -> (u8, u8) {
    let max_act_range_qk = q_cal.stats_per_head.iter()
        .chain(k_cal.stats_per_head.iter())
        .map(|s| s.activation_max)
        .fold(0.0f32, f32::max);

    let max_act_range_v = v_cal.stats_per_head.iter()
        .map(|s| s.activation_max)
        .fold(0.0f32, f32::max);

    // Default to 8 bits - future: use statistics to recommend lower precision
    let _ = max_act_range_qk; // Reserved for future bit-width recommendation
    let _ = max_act_range_v;
    (8, 8)
}

// ============================================================================
// QTC v2.0 Format
// ============================================================================

/// QTC v2.0 format for attention calibration serialization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QtcAttentionFormat {
    /// Format version
    pub version: String,
    /// Layer name
    pub layer_name: String,
    /// Q alpha per head
    pub q_alpha_per_head: Vec<f32>,
    /// K alpha per head
    pub k_alpha_per_head: Vec<f32>,
    /// V alpha per head
    pub v_alpha_per_head: Vec<f32>,
    /// Number of heads
    pub n_heads: usize,
    /// Dimension per head
    pub d_head: usize,
    /// Recommended QK bit-width
    pub recommended_bits_qk: u8,
    /// Recommended V bit-width
    pub recommended_bits_v: u8,
    /// Score statistics (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_stats: Option<ScoreStatisticsJson>,
    /// Timestamp
    pub calibration_timestamp: Option<String>,
    /// Hash of model weights used
    pub model_hash: Option<String>,
}

/// JSON-serializable score statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreStatisticsJson {
    pub max_abs_score: f32,
    pub mean_abs_score: f32,
    pub score_variance: f32,
    pub sample_count: usize,
}

impl From<&ScoreStatistics> for ScoreStatisticsJson {
    fn from(stats: &ScoreStatistics) -> Self {
        Self {
            max_abs_score: stats.max_abs_score,
            mean_abs_score: stats.mean_abs_score,
            score_variance: stats.score_variance,
            sample_count: stats.sample_count,
        }
    }
}

impl AttentionCalibration {
    /// Convert to QTC v2.0 format for serialization
    pub fn to_qtc_v2(&self) -> QtcAttentionFormat {
        QtcAttentionFormat {
            version: "2.0".to_string(),
            layer_name: self.layer_name.clone(),
            q_alpha_per_head: self.q_calibration.alpha_per_head.clone(),
            k_alpha_per_head: self.k_calibration.alpha_per_head.clone(),
            v_alpha_per_head: self.v_calibration.alpha_per_head.clone(),
            n_heads: self.q_calibration.n_heads,
            d_head: self.q_calibration.d_head,
            recommended_bits_qk: self.recommended_bits_qk,
            recommended_bits_v: self.recommended_bits_v,
            score_stats: self.score_stats.as_ref().map(|s| s.into()),
            calibration_timestamp: Some(timestamp()),
            model_hash: None,
        }
    }

    /// Create from QTC v2.0 format
    pub fn from_qtc_v2(qtc: &QtcAttentionFormat) -> Self {
        let n_heads = qtc.n_heads;
        let d_head = qtc.d_head;

        // Create placeholder statistics
        let placeholder_stats: Vec<HeadStatistics> = (0..n_heads)
            .map(|_| HeadStatistics::new(1.0, 1.0, 0.5, 0.5))
            .collect();

        Self {
            layer_name: qtc.layer_name.clone(),
            q_calibration: AttentionProjectionCalibration::new(
                qtc.q_alpha_per_head.clone(),
                placeholder_stats.clone(),
                n_heads,
                d_head,
            ),
            k_calibration: AttentionProjectionCalibration::new(
                qtc.k_alpha_per_head.clone(),
                placeholder_stats.clone(),
                n_heads,
                d_head,
            ),
            v_calibration: AttentionProjectionCalibration::new(
                qtc.v_alpha_per_head.clone(),
                placeholder_stats,
                n_heads,
                d_head,
            ),
            recommended_bits_qk: qtc.recommended_bits_qk,
            recommended_bits_v: qtc.recommended_bits_v,
            score_stats: qtc.score_stats.as_ref().map(|s| ScoreStatistics {
                max_abs_score: s.max_abs_score,
                mean_abs_score: s.mean_abs_score,
                score_variance: s.score_variance,
                sample_count: s.sample_count,
                min_score: 0.0,
                max_score: 0.0,
            }),
        }
    }

    /// Serialize to JSON string
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.to_qtc_v2())
    }

    /// Deserialize from JSON string
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let qtc: QtcAttentionFormat = serde_json::from_str(json)?;
        Ok(Self::from_qtc_v2(&qtc))
    }
}

/// Get current timestamp string
fn timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}", duration.as_secs())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_weights(d_model: usize) -> (Array2<f32>, Array2<f32>, Array2<f32>) {
        let q = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + j) as f32 * 0.01) - 0.3,
        );
        let k = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i * j) as f32 * 0.0001) - 0.2,
        );
        let v = Array2::<f32>::from_shape_fn(
            (d_model, d_model),
            |(i, j)| ((i + 2 * j) as f32 * 0.005) - 0.1,
        );
        (q, k, v)
    }

    #[test]
    fn test_head_statistics_new() {
        let stats = HeadStatistics::new(1.0, 0.5, 0.5, 0.25);
        assert!((stats.ratio - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_attention_projection_calibration_new() {
        let alpha = vec![0.3, 0.5, 0.4, 0.6];
        let stats: Vec<HeadStatistics> = alpha.iter()
            .map(|_| HeadStatistics::new(1.0, 0.5, 0.5, 0.25))
            .collect();

        let cal = AttentionProjectionCalibration::new(alpha, stats, 4, 32);

        assert_eq!(cal.n_heads, 4);
        assert_eq!(cal.d_head, 32);
        assert!((cal.mean_alpha() - 0.45).abs() < 1e-6);
    }

    #[test]
    fn test_calibrate_attention() {
        let d_model = 64;
        let n_heads = 2;
        let seq_len = 10;

        let (q_weights, k_weights, v_weights) = create_test_weights(d_model);
        let hidden_states = Array2::<f32>::from_shape_fn(
            (seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let strategy = AttentionCalibrationStrategy::MinMSE { bits: 8, alpha_steps: 20 };

        let calibration = calibrate_attention(
            &hidden_states,
            &q_weights,
            &k_weights,
            &v_weights,
            &config,
            "test_layer".to_string(),
            strategy,
        );

        assert_eq!(calibration.layer_name, "test_layer");
        assert_eq!(calibration.q_calibration.n_heads, n_heads);
        assert_eq!(calibration.k_calibration.n_heads, n_heads);
        assert_eq!(calibration.v_calibration.n_heads, n_heads);
        assert_eq!(calibration.q_calibration.alpha_per_head.len(), n_heads);
    }

    #[test]
    fn test_score_statistics() {
        let d_model = 64;
        let n_heads = 2;
        let d_head = d_model / n_heads;
        let batch_size = 1;
        let seq_len = 10;

        let q_proj = Array2::<f32>::from_shape_fn(
            (seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );
        let k_proj = Array2::<f32>::from_shape_fn(
            (seq_len, d_model),
            |(t, d)| (t as f32 * 0.05) + (d as f32 * 0.02),
        );

        let stats = collect_score_statistics(&q_proj, &k_proj, batch_size, seq_len, n_heads, d_head);

        assert!(stats.max_abs_score > 0.0);
        assert!(stats.mean_abs_score > 0.0);
        assert!(stats.score_variance >= 0.0);
        assert_eq!(stats.sample_count, batch_size * n_heads * seq_len * seq_len);
    }

    #[test]
    fn test_qtc_v2_serialization() {
        let d_model = 64;
        let n_heads = 2;
        let seq_len = 10;

        let (q_weights, k_weights, v_weights) = create_test_weights(d_model);
        let hidden_states = Array2::<f32>::from_shape_fn(
            (seq_len, d_model),
            |(t, d)| (t as f32 * 0.1) + (d as f32 * 0.01),
        );

        let config = AttentionConfig::new(d_model, n_heads, 8, 8);
        let strategy = AttentionCalibrationStrategy::FixedAlpha(0.5);

        let calibration = calibrate_attention(
            &hidden_states,
            &q_weights,
            &k_weights,
            &v_weights,
            &config,
            "test_layer".to_string(),
            strategy,
        );

        // Serialize to JSON
        let json = calibration.to_json().unwrap();
        assert!(json.contains("\"version\": \"2.0\""));
        assert!(json.contains("\"layer_name\": \"test_layer\""));

        // Deserialize back
        let restored = AttentionCalibration::from_json(&json).unwrap();
        assert_eq!(restored.layer_name, "test_layer");
        assert_eq!(restored.q_calibration.n_heads, n_heads);
    }

    #[test]
    fn test_find_optimal_alpha_mse() {
        // Test with balanced A/B
        let alpha = find_optimal_alpha_mse(1.0, 1.0, 8, 100);
        assert!(alpha >= 0.0 && alpha <= 1.0);

        // Test with moderate A >> B
        let alpha_high_a = find_optimal_alpha_mse(5.0, 1.0, 8, 100);
        // Test with moderate A << B
        let alpha_high_b = find_optimal_alpha_mse(1.0, 5.0, 8, 100);

        // Both should be valid alphas
        assert!(alpha_high_a >= 0.0 && alpha_high_a <= 1.0);
        assert!(alpha_high_b >= 0.0 && alpha_high_b <= 1.0);

        // Test extreme cases still return valid alpha
        let alpha_extreme = find_optimal_alpha_mse(100.0, 0.01, 8, 100);
        assert!(alpha_extreme >= 0.0 && alpha_extreme <= 1.0);
    }

    #[test]
    fn test_ratio_threshold_strategy() {
        // Low ratio: A/B < 0.5
        let alpha_low = compute_optimal_alpha_for_head(
            0.3, 1.0,
            &AttentionCalibrationStrategy::RatioThreshold,
        );
        assert!((alpha_low - 0.17).abs() < 0.01);

        // High ratio: A/B > 1.0
        let alpha_high = compute_optimal_alpha_for_head(
            2.0, 1.0,
            &AttentionCalibrationStrategy::RatioThreshold,
        );
        assert!((alpha_high - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_fixed_alpha_strategy() {
        let alpha = compute_optimal_alpha_for_head(
            1.0, 1.0,
            &AttentionCalibrationStrategy::FixedAlpha(0.75),
        );
        assert!((alpha - 0.75).abs() < 1e-6);
    }
}
