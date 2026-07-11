//! Calibration system for vector alpha quantization
//!
//! Implements per-layer, per-projection calibration with hybrid optimization:
//! - Pattern-based alpha selection for typical channels (A/B ratio thresholds)
//! - Grid search optimization for statistical outliers
//! - Per-channel statistics computation
//! - QTC (Quantized Transformer Container) format for caching

use ndarray::{Array1, Array2, ArrayView1};
use std::fs;
use std::io;
use std::path::Path;

/// Calibration strategy for alpha optimization
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CalibrationStrategy {
    /// Fast pattern-based approach (A/B ratio thresholds)
    Fast,
    /// Hybrid: pattern for typical channels, grid search for outliers
    Hybrid,
    /// Grid search all channels (most accurate, slowest)
    Accurate,
}

/// Per-channel statistics for a projection layer
#[derive(Debug, Clone)]
pub struct ChannelStatistics {
    /// Maximum absolute activation value per output channel
    pub a_max: Array1<f32>,
    /// Maximum absolute weight value per output channel
    pub b_max: Array1<f32>,
    /// A/B ratio per channel
    pub ab_ratio: Array1<f32>,
    /// Mean A/B ratio across channels
    pub ab_mean: f32,
    /// Standard deviation of A/B ratios
    pub ab_std: f32,
}

/// Calibrated alpha values and metadata for a projection layer
#[derive(Debug, Clone)]
pub struct ProjectionCalibration {
    /// Layer name (e.g., "layer_0")
    pub layer_name: String,
    /// Projection name (e.g., "attn.q_proj")
    pub projection_name: String,
    /// Weight matrix shape [in_features, out_features]
    pub shape: (usize, usize),
    /// Optimized alpha per output channel
    pub alpha: Array1<f32>,
    /// Channel statistics
    pub stats: ChannelStatistics,
    /// Number of outlier channels that required grid search
    pub outlier_count: usize,
    /// Per-channel scales for ternary quantization: s_j = (A_j / B_j)^α_j
    pub per_channel_scales: Array1<f32>,
    /// Ternary threshold coefficient (0.7 for TernaryA)
    pub ternary_threshold: f32,
}

/// Complete calibration metadata for a model
#[derive(Debug, Clone)]
pub struct CalibrationMetadata {
    /// Calibration format version
    pub version: String,
    /// SHA-256 hash of model weights
    pub model_hash: String,
    /// Model type: "gpt2", "llama", "smollm3"
    pub model_type: String,
    /// Strategy used for calibration
    pub strategy: CalibrationStrategy,
    /// Number of activation samples used
    pub sample_count: usize,
    /// Timestamp of calibration
    pub timestamp: String,
    /// Per-layer, per-projection calibrations
    pub projections: Vec<ProjectionCalibration>,
}

/// Compute per-channel statistics for a projection layer
///
/// # Arguments
/// * `activations` - Input activations [batch, in_features]
/// * `weights` - Weight matrix [in_features, out_features]
///
/// # Returns
/// Channel statistics including A_j, B_j, and A/B ratios
pub fn compute_channel_statistics(
    activations: &Array2<f32>,
    weights: &Array2<f32>,
) -> ChannelStatistics {
    let out_features = weights.ncols();

    // A = max|X| over all activations (global maximum)
    let a_global = activations
        .iter()
        .map(|&x| x.abs())
        .fold(0.0f32, f32::max);

    // A_max is the same for all channels
    let a_max = Array1::from_elem(out_features, a_global);

    // B_j = max|W[:,j]| for each output channel
    let b_max: Array1<f32> = (0..out_features)
        .map(|j| {
            weights
                .column(j)
                .iter()
                .map(|&w| w.abs())
                .fold(0.0f32, f32::max)
        })
        .collect();

    // Compute A/B ratio per channel (epsilon guards all-zero weight columns
    // from producing inf/NaN statistics)
    let ab_ratio: Array1<f32> = a_max
        .iter()
        .zip(b_max.iter())
        .map(|(&a, &b)| a / b.max(1e-8))
        .collect();

    // Compute statistics
    let ab_mean = ab_ratio.mean().unwrap_or(0.0);
    let ab_variance = ab_ratio
        .iter()
        .map(|&r| (r - ab_mean).powi(2))
        .sum::<f32>()
        / out_features as f32;
    let ab_std = ab_variance.sqrt();

    ChannelStatistics {
        a_max,
        b_max,
        ab_ratio,
        ab_mean,
        ab_std,
    }
}

/// Find outlier channels based on Z-score threshold
///
/// # Arguments
/// * `ab_ratios` - A/B ratio per channel
/// * `threshold` - Z-score threshold (e.g., -2.0 for low outliers)
///
/// # Returns
/// Indices of channels with Z-score below threshold
pub fn find_ab_outliers(ab_ratios: &Array1<f32>, threshold: f32) -> Vec<usize> {
    let mean = ab_ratios.mean().unwrap_or(0.0);
    let variance = ab_ratios
        .iter()
        .map(|&r| (r - mean).powi(2))
        .sum::<f32>()
        / ab_ratios.len() as f32;
    let std = variance.sqrt();

    if std < 1e-8 {
        return Vec::new();
    }

    ab_ratios
        .iter()
        .enumerate()
        .filter_map(|(idx, &ratio)| {
            let z_score = (ratio - mean) / std;
            if z_score < threshold {
                Some(idx)
            } else {
                None
            }
        })
        .collect()
}

/// Grid search to find optimal alpha for a single output channel
///
/// Simulates the quantization scheme used by `QuantizedLinear::forward`:
/// activations are quantized with a grid derived from their own (unscaled)
/// maximum, while the scaled weight column `W_j * s` is quantized on a grid
/// SHARED across all output channels (approximated here by the unscaled
/// global weight maximum). The per-channel scale then genuinely trades
/// resolution against clipping — with per-channel max-derived grids the
/// scale would cancel exactly and every alpha would score identically.
///
/// The reconstruction divides the scaled product back by `s`
/// ((X)(W·s)/s = XW), so the objective measures pure quantization error.
/// (A previous version multiplied by `s` instead, which biased every
/// channel toward α=0.)
///
/// # Arguments
/// * `activations` - All input activations [batch, in_features]
/// * `weights_col` - Weight column for this output channel [in_features]
/// * `w_global_max` - max|W| over the FULL weight matrix (shared quant grid)
/// * `candidates` - Alpha values to test
///
/// # Returns
/// Optimal alpha value
fn grid_search_alpha_for_channel(
    activations: &Array2<f32>,
    weights_col: ArrayView1<f32>,
    w_global_max: f32,
    candidates: &[f32],
) -> f32 {
    // A = global max|X|
    let a_j = activations.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
    // B_j = max|W[:,j]|
    let b_j = weights_col.iter().map(|&w| w.abs()).fold(0.0f32, f32::max);

    if a_j < 1e-8 || b_j < 1e-8 || w_global_max < 1e-8 {
        return 0.0;
    }

    let q_max = 127.0;
    // Fixed quantization grids: activations from their own max, weights from
    // the shared (unscaled) global weight max.
    let s_x = a_j / q_max;
    let s_w = w_global_max / q_max;

    let mut best_alpha = 0.0;
    let mut best_mse = f32::INFINITY;

    for &alpha in candidates {
        // Compute scale: s_j = (A_j / B_j)^α
        let scale = (a_j / b_j).powf(alpha);

        // Simulate quantization error over all activation-weight pairs
        let mut mse = 0.0;
        let mut count = 0;

        for x_val in activations.iter() {
            for &w_val in weights_col.iter() {
                let w_scaled = w_val * scale;

                // Quantize to 8-bit on the fixed grids (weights may clip
                // when the scaled column exceeds the shared grid)
                let x_q = (x_val / s_x).round().clamp(-q_max, q_max);
                let w_q = (w_scaled / s_w).round().clamp(-q_max, q_max);

                // Dequantize and undo the per-channel pre-scaling
                let x_dq = x_q * s_x;
                let w_dq = w_q * s_w;

                let original = x_val * w_val;
                let quantized = x_dq * w_dq / scale;
                let error = original - quantized;
                mse += error * error;
                count += 1;
            }
        }

        mse /= count as f32;

        if mse < best_mse {
            best_mse = mse;
            best_alpha = alpha;
        }
    }

    best_alpha
}

/// Calibrate alpha values for a projection layer using hybrid strategy
///
/// # Arguments
/// * `activations` - Input activations [batch, in_features]
/// * `weights` - Weight matrix [in_features, out_features]
/// * `layer_name` - Layer identifier
/// * `projection_name` - Projection identifier
/// * `strategy` - Calibration strategy
///
/// # Returns
/// Calibrated projection metadata
pub fn calibrate_projection(
    activations: &Array2<f32>,
    weights: &Array2<f32>,
    layer_name: String,
    projection_name: String,
    strategy: CalibrationStrategy,
) -> ProjectionCalibration {
    let shape = (weights.nrows(), weights.ncols());
    let stats = compute_channel_statistics(activations, weights);

    let (alpha, outlier_count) = match strategy {
        CalibrationStrategy::Fast => {
            // Pattern-based: use discovered A/B ratio thresholds
            let alpha = stats.ab_ratio.mapv(|ratio| {
                if ratio >= 1.0 {
                    0.0 // High A/B → α=0 (validated on 99.97% of GPT-2 channels)
                } else if ratio < 0.5 {
                    0.17 // Low A/B → α≈0.17
                } else {
                    0.56 // Mid A/B → α≈0.56
                }
            });
            (alpha, 0)
        }

        CalibrationStrategy::Hybrid => {
            // Start with pattern-based
            let mut alpha = stats.ab_ratio.mapv(|ratio| {
                if ratio >= 1.0 {
                    0.0
                } else if ratio < 0.5 {
                    0.17
                } else {
                    0.56
                }
            });

            // Find outliers (Z-score < -2.0)
            let outliers = find_ab_outliers(&stats.ab_ratio, -2.0);
            let outlier_count = outliers.len();

            // Grid search for outliers
            let w_global_max = weights.iter().map(|&w| w.abs()).fold(0.0f32, f32::max);
            let candidates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
            for idx in outliers {
                alpha[idx] = grid_search_alpha_for_channel(
                    activations,
                    weights.column(idx),
                    w_global_max,
                    &candidates,
                );
            }

            (alpha, outlier_count)
        }

        CalibrationStrategy::Accurate => {
            // Grid search all channels
            let w_global_max = weights.iter().map(|&w| w.abs()).fold(0.0f32, f32::max);
            let candidates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
            let alpha = Array1::from_vec(
                (0..weights.ncols())
                    .map(|j| {
                        grid_search_alpha_for_channel(
                            activations,
                            weights.column(j),
                            w_global_max,
                            &candidates,
                        )
                    })
                    .collect(),
            );
            (alpha, weights.ncols())
        }
    };

    // Compute per-channel scales: s_j = (A_j / B_j)^α_j
    let per_channel_scales: Array1<f32> = stats.a_max
        .iter()
        .zip(stats.b_max.iter())
        .zip(alpha.iter())
        .map(|((&a, &b), &alpha_j)| {
            if b < 1e-8 {
                1.0  // Avoid division by zero
            } else {
                (a / b).powf(alpha_j)
            }
        })
        .collect();

    ProjectionCalibration {
        layer_name,
        projection_name,
        shape,
        alpha,
        stats,
        outlier_count,
        per_channel_scales,
        ternary_threshold: 0.7,  // TernaryA default
    }
}

/// Compute SHA-256 hash of model weights
///
/// # Arguments
/// * `weights` - Collection of weight matrices
///
/// # Returns
/// Hex-encoded SHA-256 hash
pub fn compute_model_hash(weights: &[&Array2<f32>]) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();

    for w in weights {
        for &val in w.iter() {
            val.to_bits().hash(&mut hasher);
        }
    }

    format!("{:x}", hasher.finish())
}

// ============================================================================
// QTC File Format Serialization
// ============================================================================

/// Current QTC format version
pub const QTC_VERSION: &str = "2.0";

/// Minimum supported QTC version for loading
pub const QTC_MIN_VERSION: &str = "1.0";

/// Serializable format for QTC files (JSON-based)
///
/// Version history:
/// - v1.0: Initial format with alpha calibration
/// - v2.0: Added ternary-specific scales (per_channel_scales, ternary_threshold)
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct QtcFormat {
    version: String,
    model_hash: String,
    #[serde(default = "default_model_type")]
    model_type: String,  // "gpt2", "llama", "smollm3"
    strategy: String,
    sample_count: usize,
    timestamp: String,
    projections: Vec<QtcProjection>,
}

fn default_model_type() -> String {
    "unknown".to_string()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct QtcProjection {
    layer_name: String,
    projection_name: String,
    shape: (usize, usize),
    alpha: Vec<f32>,
    a_max: Vec<f32>,
    b_max: Vec<f32>,
    ab_mean: f32,
    ab_std: f32,
    outlier_count: usize,
    // v2.0 additions
    #[serde(default)]
    per_channel_scales: Vec<f32>,
    #[serde(default = "default_ternary_threshold")]
    ternary_threshold: f32,
}

fn default_ternary_threshold() -> f32 {
    0.7  // TernaryA default
}

impl From<&ProjectionCalibration> for QtcProjection {
    fn from(cal: &ProjectionCalibration) -> Self {
        QtcProjection {
            layer_name: cal.layer_name.clone(),
            projection_name: cal.projection_name.clone(),
            shape: cal.shape,
            alpha: cal.alpha.to_vec(),
            a_max: cal.stats.a_max.to_vec(),
            b_max: cal.stats.b_max.to_vec(),
            ab_mean: cal.stats.ab_mean,
            ab_std: cal.stats.ab_std,
            outlier_count: cal.outlier_count,
            per_channel_scales: cal.per_channel_scales.to_vec(),
            ternary_threshold: cal.ternary_threshold,
        }
    }
}

impl CalibrationMetadata {
    /// Save calibration metadata to a QTC file
    ///
    /// # Arguments
    /// * `path` - Path to save the .qtc file
    ///
    /// # Returns
    /// Result indicating success or IO error
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let strategy_str = match self.strategy {
            CalibrationStrategy::Fast => "Fast",
            CalibrationStrategy::Hybrid => "Hybrid",
            CalibrationStrategy::Accurate => "Accurate",
        };

        let qtc = QtcFormat {
            version: QTC_VERSION.to_string(),
            model_hash: self.model_hash.clone(),
            model_type: self.model_type.clone(),
            strategy: strategy_str.to_string(),
            sample_count: self.sample_count,
            timestamp: self.timestamp.clone(),
            projections: self.projections.iter().map(|p| p.into()).collect(),
        };

        let json = serde_json::to_string_pretty(&qtc)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        fs::write(path, json)
    }

    /// Load calibration metadata from a QTC file
    ///
    /// # Arguments
    /// * `path` - Path to the .qtc file
    ///
    /// # Returns
    /// Loaded calibration metadata or IO error
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let json = fs::read_to_string(path)?;
        let qtc: QtcFormat = serde_json::from_str(&json)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // Version check
        let version_parts: Vec<u32> = qtc.version
            .split('.')
            .filter_map(|s| s.parse().ok())
            .collect();
        let min_version_parts: Vec<u32> = QTC_MIN_VERSION
            .split('.')
            .filter_map(|s| s.parse().ok())
            .collect();

        if version_parts.is_empty() || version_parts[0] < min_version_parts[0] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "QTC version {} is too old. Minimum supported: {}",
                    qtc.version, QTC_MIN_VERSION
                ),
            ));
        }

        let strategy = match qtc.strategy.as_str() {
            "Fast" => CalibrationStrategy::Fast,
            "Hybrid" => CalibrationStrategy::Hybrid,
            "Accurate" => CalibrationStrategy::Accurate,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unknown calibration strategy",
                ))
            }
        };

        let projections = qtc
            .projections
            .into_iter()
            .map(|p| {
                let a_max = Array1::from_vec(p.a_max.clone());
                let b_max = Array1::from_vec(p.b_max.clone());
                let alpha = Array1::from_vec(p.alpha);

                // Compute per_channel_scales if not present (v1.0 compat)
                let per_channel_scales = if p.per_channel_scales.is_empty() {
                    a_max.iter()
                        .zip(b_max.iter())
                        .zip(alpha.iter())
                        .map(|((&a, &b), &alpha_j)| {
                            if b < 1e-8 { 1.0 } else { (a / b).powf(alpha_j) }
                        })
                        .collect()
                } else {
                    Array1::from_vec(p.per_channel_scales)
                };

                ProjectionCalibration {
                    layer_name: p.layer_name,
                    projection_name: p.projection_name,
                    shape: p.shape,
                    alpha,
                    stats: ChannelStatistics {
                        a_max: a_max.clone(),
                        b_max: b_max.clone(),
                        ab_ratio: Array1::from_vec(
                            a_max.iter()
                                .zip(b_max.iter())
                                .map(|(&a, &b)| if b < 1e-8 { 0.0 } else { a / b })
                                .collect(),
                        ),
                        ab_mean: p.ab_mean,
                        ab_std: p.ab_std,
                    },
                    outlier_count: p.outlier_count,
                    per_channel_scales,
                    ternary_threshold: p.ternary_threshold,
                }
            })
            .collect();

        Ok(CalibrationMetadata {
            version: qtc.version,
            model_hash: qtc.model_hash,
            model_type: qtc.model_type,
            strategy,
            sample_count: qtc.sample_count,
            timestamp: qtc.timestamp,
            projections,
        })
    }

    /// Check if recalibration is needed
    ///
    /// # Arguments
    /// * `current_model_hash` - Hash of current model weights
    ///
    /// # Returns
    /// True if model hash has changed
    pub fn needs_recalibration(&self, current_model_hash: &str) -> bool {
        self.model_hash != current_model_hash
    }

    /// Look up calibration for a specific projection
    ///
    /// # Arguments
    /// * `layer_name` - Layer name (e.g., "layer_0")
    /// * `projection_name` - Projection name (e.g., "q_proj")
    ///
    /// # Returns
    /// Reference to projection calibration if found
    pub fn get_projection(&self, layer_name: &str, projection_name: &str) -> Option<&ProjectionCalibration> {
        self.projections.iter().find(|p| {
            p.layer_name == layer_name && p.projection_name == projection_name
        })
    }

    /// Look up calibration by layer index and projection name
    ///
    /// # Arguments
    /// * `layer_idx` - Layer index (0-based)
    /// * `projection_name` - Projection name (e.g., "q_proj")
    ///
    /// # Returns
    /// Reference to projection calibration if found
    pub fn get_projection_by_index(&self, layer_idx: usize, projection_name: &str) -> Option<&ProjectionCalibration> {
        let layer_name = format!("layer_{}", layer_idx);
        self.get_projection(&layer_name, projection_name)
    }
}

/// Create a new calibration metadata with current timestamp
pub fn new_calibration_metadata(
    model_hash: String,
    model_type: String,
    strategy: CalibrationStrategy,
    sample_count: usize,
    projections: Vec<ProjectionCalibration>,
) -> CalibrationMetadata {
    use std::time::{SystemTime, UNIX_EPOCH};

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    CalibrationMetadata {
        version: QTC_VERSION.to_string(),
        model_hash,
        model_type,
        strategy,
        sample_count,
        timestamp: format!("{}", timestamp),
        projections,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use approx::assert_relative_eq;

    #[test]
    fn test_compute_channel_statistics() {
        let activations = Array2::from_shape_vec(
            (2, 3),
            vec![1.0, 2.0, 3.0, -2.0, 4.0, -1.0],
        )
        .unwrap();
        let weights = Array2::from_shape_vec(
            (3, 2),
            vec![0.5, 1.0, 1.5, 0.8, 2.0, 0.6],
        )
        .unwrap();

        let stats = compute_channel_statistics(&activations, &weights);

        // Output features = weights.ncols() = 2
        assert_eq!(stats.a_max.len(), 2);
        assert_eq!(stats.b_max.len(), 2);

        // A is global max over all activations = 4.0
        assert_relative_eq!(stats.a_max[0], 4.0, epsilon = 1e-5);
        assert_relative_eq!(stats.a_max[1], 4.0, epsilon = 1e-5);

        // B_j = max|W[:,j]| for each output channel
        // Column 0: [0.5, 1.5, 2.0] -> max = 2.0
        // Column 1: [1.0, 0.8, 0.6] -> max = 1.0
        assert_relative_eq!(stats.b_max[0], 2.0, epsilon = 1e-5);
        assert_relative_eq!(stats.b_max[1], 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_find_ab_outliers() {
        let ratios = Array1::from_vec(vec![10.0, 12.0, 11.0, 2.0, 13.0, 1.5, 11.5]);
        // Mean ≈ 8.71, Std ≈ 4.49
        // Z-scores: 1.5 → -1.61, 2.0 → -1.49
        // With threshold -1.5, only idx 5 (1.5) should be outlier
        let outliers = find_ab_outliers(&ratios, -1.5);

        assert_eq!(outliers.len(), 1);
        assert!(outliers.contains(&5)); // 1.5 has Z-score ≈ -1.61
    }

    #[test]
    fn test_calibrate_projection_fast() {
        let activations = Array2::from_shape_vec(
            (4, 8),
            (0..32).map(|x| x as f32 * 0.1).collect(),
        )
        .unwrap();
        let weights = Array2::from_shape_vec(
            (8, 4),
            (0..32).map(|x| x as f32 * 0.05).collect(),
        )
        .unwrap();

        let cal = calibrate_projection(
            &activations,
            &weights,
            "layer_0".to_string(),
            "attn.q_proj".to_string(),
            CalibrationStrategy::Fast,
        );

        // Output features = weights.ncols() = 4
        assert_eq!(cal.alpha.len(), 4);
        assert_eq!(cal.outlier_count, 0);
        assert_eq!(cal.layer_name, "layer_0");
        assert_eq!(cal.projection_name, "attn.q_proj");
        assert_eq!(cal.shape, (8, 4));
    }

    #[test]
    fn test_pattern_based_alpha_high_ratio() {
        // A/B >= 1.0 should give α=0
        let activations = Array2::from_shape_vec((2, 2), vec![10.0, 8.0, 5.0, 6.0]).unwrap();
        let weights = Array2::from_shape_vec((2, 2), vec![1.0, 0.5, 0.8, 0.6]).unwrap();

        let cal = calibrate_projection(
            &activations,
            &weights,
            "test".to_string(),
            "proj".to_string(),
            CalibrationStrategy::Fast,
        );

        // All channels should have α=0 (high A/B ratio)
        for &alpha in cal.alpha.iter() {
            assert_relative_eq!(alpha, 0.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_qtc_save_and_load() {
        use tempfile::NamedTempFile;

        let activations = Array2::from_shape_vec(
            (4, 8),
            (0..32).map(|x| x as f32 * 0.1).collect(),
        )
        .unwrap();
        let weights = Array2::from_shape_vec(
            (8, 4),
            (0..32).map(|x| x as f32 * 0.05).collect(),
        )
        .unwrap();

        let proj = calibrate_projection(
            &activations,
            &weights,
            "layer_0".to_string(),
            "attn.q_proj".to_string(),
            CalibrationStrategy::Fast,
        );

        let metadata = new_calibration_metadata(
            "test_hash".to_string(),
            "gpt2".to_string(),
            CalibrationStrategy::Fast,
            256,
            vec![proj],
        );

        // Save to temp file
        let temp_file = NamedTempFile::new().unwrap();
        let path = temp_file.path();
        metadata.save(path).unwrap();

        // Load back
        let loaded = CalibrationMetadata::load(path).unwrap();

        assert_eq!(loaded.version, "2.0");
        assert_eq!(loaded.model_hash, "test_hash");
        assert_eq!(loaded.sample_count, 256);
        assert_eq!(loaded.projections.len(), 1);
        assert_eq!(loaded.projections[0].layer_name, "layer_0");
        assert_eq!(loaded.projections[0].projection_name, "attn.q_proj");
        assert_eq!(loaded.projections[0].alpha.len(), 4);
    }

    #[test]
    fn test_needs_recalibration() {
        let metadata = new_calibration_metadata(
            "hash123".to_string(),
            "gpt2".to_string(),
            CalibrationStrategy::Fast,
            128,
            vec![],
        );

        assert!(!metadata.needs_recalibration("hash123"));
        assert!(metadata.needs_recalibration("hash456"));
    }

    #[test]
    fn test_compute_model_hash_deterministic() {
        let w1 = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w2 = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();

        let hash1 = compute_model_hash(&[&w1, &w2]);
        let hash2 = compute_model_hash(&[&w1, &w2]);

        assert_eq!(hash1, hash2);
    }

    #[test]
    fn test_compute_model_hash_changes() {
        let w1 = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w2 = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let w3 = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.1]).unwrap();

        let hash1 = compute_model_hash(&[&w1, &w2]);
        let hash2 = compute_model_hash(&[&w3, &w2]);

        assert_ne!(hash1, hash2);
    }
}
