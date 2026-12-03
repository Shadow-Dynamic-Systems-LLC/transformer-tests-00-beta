//! Synthetic Data Generation for Testing
//!
//! Generates synthetic activation and weight matrices for testing quantization algorithms.

use ndarray::Array2;
use rand::SeedableRng;
use rand_distr::{Distribution, LogNormal, Normal};

/// Mode for data generation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationMode {
    /// Standard Gaussian distribution N(0, 1)
    Gaussian,
    /// Mixed Gaussian with per-channel scale variation
    GaussianMixed,
}

/// Generate synthetic X (activations) and W (weights) for testing
///
/// # Arguments
/// * `batch_size` - Number of samples in batch
/// * `dim_in` - Input dimension
/// * `dim_out` - Output dimension (number of channels)
/// * `mode` - Generation mode (Gaussian or GaussianMixed)
/// * `seed` - Random seed for reproducibility
///
/// # Returns
/// Tuple of (X, W) where:
/// - X: (batch_size, dim_in) activation matrix
/// - W: (dim_in, dim_out) weight matrix
///
/// # Example
/// ```
/// use sds_quantization::data_generation::{generate_channel_batch, GenerationMode};
///
/// let (x, w) = generate_channel_batch(16, 64, 64, GenerationMode::Gaussian, Some(42));
/// assert_eq!(x.dim(), (16, 64));
/// assert_eq!(w.dim(), (64, 64));
/// ```
pub fn generate_channel_batch(
    batch_size: usize,
    dim_in: usize,
    dim_out: usize,
    mode: GenerationMode,
    seed: Option<u64>,
) -> (Array2<f32>, Array2<f32>) {
    let mut rng = if let Some(s) = seed {
        rand::rngs::StdRng::seed_from_u64(s)
    } else {
        rand::rngs::StdRng::from_entropy()
    };

    match mode {
        GenerationMode::Gaussian => {
            // X ~ N(0, 1), W ~ N(0, 1)
            let normal = Normal::new(0.0, 1.0).unwrap();

            let x_vec: Vec<f32> = (0..batch_size * dim_in)
                .map(|_| normal.sample(&mut rng))
                .collect();
            let x = Array2::from_shape_vec((batch_size, dim_in), x_vec).unwrap();

            let w_vec: Vec<f32> = (0..dim_in * dim_out)
                .map(|_| normal.sample(&mut rng))
                .collect();
            let w = Array2::from_shape_vec((dim_in, dim_out), w_vec).unwrap();

            (x, w)
        }
        GenerationMode::GaussianMixed => {
            // X ~ N(0, 1)
            let normal = Normal::new(0.0, 1.0).unwrap();
            let x_vec: Vec<f32> = (0..batch_size * dim_in)
                .map(|_| normal.sample(&mut rng))
                .collect();
            let x = Array2::from_shape_vec((batch_size, dim_in), x_vec).unwrap();

            // Per-channel scales ~ LogNormal(0, 1)
            let lognormal = LogNormal::new(0.0, 1.0).unwrap();
            let scales: Vec<f32> = (0..dim_out).map(|_| lognormal.sample(&mut rng)).collect();

            // W ~ N(0, 1) * scale per channel
            let mut w = Array2::zeros((dim_in, dim_out));
            for j in 0..dim_out {
                for i in 0..dim_in {
                    w[[i, j]] = normal.sample(&mut rng) * scales[j];
                }
            }

            (x, w)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_generate_gaussian_dimensions() {
        let (x, w) = generate_channel_batch(16, 32, 64, GenerationMode::Gaussian, Some(42));

        assert_eq!(x.dim(), (16, 32));
        assert_eq!(w.dim(), (32, 64));
    }

    #[test]
    fn test_generate_gaussian_statistics() {
        let (x, w) = generate_channel_batch(1000, 100, 100, GenerationMode::Gaussian, Some(42));

        // For N(0, 1), mean should be close to 0 and std close to 1
        let x_mean = x.mean().unwrap();
        let w_mean = w.mean().unwrap();

        assert_abs_diff_eq!(x_mean, 0.0, epsilon = 0.1);
        assert_abs_diff_eq!(w_mean, 0.0, epsilon = 0.1);

        // Check standard deviation
        let x_std = x.mapv(|v| (v - x_mean).powi(2)).mean().unwrap().sqrt();
        let w_std = w.mapv(|v| (v - w_mean).powi(2)).mean().unwrap().sqrt();

        assert_abs_diff_eq!(x_std, 1.0, epsilon = 0.1);
        assert_abs_diff_eq!(w_std, 1.0, epsilon = 0.1);
    }

    #[test]
    fn test_generate_mixed_dimensions() {
        let (x, w) = generate_channel_batch(16, 32, 64, GenerationMode::GaussianMixed, Some(42));

        assert_eq!(x.dim(), (16, 32));
        assert_eq!(w.dim(), (32, 64));
    }

    #[test]
    fn test_generate_mixed_per_channel_variance() {
        let (_, w) = generate_channel_batch(1000, 100, 10, GenerationMode::GaussianMixed, Some(42));

        // Different channels should have different scales
        let mut channel_stds = Vec::new();
        for j in 0..10 {
            let channel = w.column(j);
            let mean = channel.mean().unwrap();
            let std = channel.mapv(|v| (v - mean).powi(2)).mean().unwrap().sqrt();
            channel_stds.push(std);
        }

        // Check that not all channels have the same std (they're scaled differently)
        let min_std = channel_stds.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_std = channel_stds.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        // With LogNormal(0, 1) scales, we expect significant variation
        assert!(max_std / min_std > 2.0, "Expected channel variation");
    }

    #[test]
    fn test_reproducibility_with_seed() {
        let (x1, w1) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, Some(123));
        let (x2, w2) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, Some(123));

        // Same seed should produce identical results
        for i in 0..10 {
            for j in 0..10 {
                assert_eq!(x1[[i, j]], x2[[i, j]]);
                assert_eq!(w1[[i, j]], w2[[i, j]]);
            }
        }
    }

    #[test]
    fn test_different_seeds_produce_different_data() {
        let (x1, _) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, Some(123));
        let (x2, _) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, Some(456));

        // Different seeds should produce different results
        let mut different_count = 0;
        for i in 0..10 {
            for j in 0..10 {
                if x1[[i, j]] != x2[[i, j]] {
                    different_count += 1;
                }
            }
        }

        assert!(different_count > 90, "Expected most values to differ");
    }

    #[test]
    fn test_no_seed_produces_different_data() {
        let (x1, _) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, None);
        let (x2, _) = generate_channel_batch(10, 10, 10, GenerationMode::Gaussian, None);

        // Without seed, results should be different
        let mut different_count = 0;
        for i in 0..10 {
            for j in 0..10 {
                if x1[[i, j]] != x2[[i, j]] {
                    different_count += 1;
                }
            }
        }

        assert!(different_count > 50, "Expected many values to differ");
    }

    #[test]
    fn test_small_dimensions() {
        let (x, w) = generate_channel_batch(1, 1, 1, GenerationMode::Gaussian, Some(42));

        assert_eq!(x.dim(), (1, 1));
        assert_eq!(w.dim(), (1, 1));
    }

    #[test]
    fn test_large_dimensions() {
        let (x, w) = generate_channel_batch(100, 500, 200, GenerationMode::GaussianMixed, Some(42));

        assert_eq!(x.dim(), (100, 500));
        assert_eq!(w.dim(), (500, 200));
    }
}
