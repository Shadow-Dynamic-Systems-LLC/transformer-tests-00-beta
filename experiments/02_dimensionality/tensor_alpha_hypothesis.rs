//! Tensor Alpha Hypothesis: Exploring Multi-Dimensional Alpha
//!
//! This experiment explores whether alpha should be:
//! 1. Scalar: Single α for all
//! 2. Vector: Per-output-channel α_j
//! 3. Matrix: Per-connection α_ij (input i, output j)
//! 4. 3D Tensor: Per-sample-connection α_bij (batch b, input i, output j)
//!
//! Mathematical Framework:
//! - Scalar:  s_j = (A_j / B_j)^α
//! - Vector:  s_j = (A_j / B_j)^{α_j}
//! - Matrix:  s_ij = (A_ij / B_ij)^{α_ij}  [per-connection scaling]
//! - Tensor:  s_bij = (A_bij / B_ij)^{α_bij} [per-sample-connection]

use ndarray::{Array1, Array2, Array3, Axis};
use sds_quantization::{
    data_generation::{generate_channel_batch, GenerationMode},
    quantization::uniform_symmetric_quantize,
};
use std::fs::File;
use std::io::Write;

/// Calculate MSE helper - simplified for different alpha dimensionalities
fn calculate_mse_simple(original: &Array2<f32>, quantized: &Array2<f32>) -> f32 {
    let diff = original - quantized;
    (diff.mapv(|x| x * x).sum() / diff.len() as f32).sqrt()
}

/// Scalar alpha approach (baseline)
fn test_scalar_alpha(x: &Array2<f32>, w: &Array2<f32>, alpha: f32) -> (f32, String) {
    let a: Array1<f32> = x.map_axis(Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });
    let b: Array1<f32> = w.map_axis(Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });

    // Unified: s_j = (A_j / B_j)^α
    let scales = (&a / &b).mapv(|r| r.powf(alpha));

    let x_scaled = x / &scales;
    let w_scaled = w * &scales;

    let x_q = uniform_symmetric_quantize(&x_scaled, 8, None, 1e-8);
    let w_q = uniform_symmetric_quantize(&w_scaled, 8, None, 1e-8);

    let x_dq = x_q.quantized.mapv(|v| v as f32) * x_q.scale[0];
    let w_dq = w_q.quantized.mapv(|v| v as f32) * w_q.scale[0];

    let original = x.dot(w);
    let quantized = x_dq.dot(&w_dq);

    let mse = calculate_mse_simple(&original, &quantized);
    (mse, format!("α={:.2}", alpha))
}

/// Vector alpha approach (per-output-channel)
fn test_vector_alpha(x: &Array2<f32>, w: &Array2<f32>, alpha_vec: &Array1<f32>) -> (f32, String) {
    let a: Array1<f32> = x.map_axis(Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });
    let b: Array1<f32> = w.map_axis(Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });

    // s_j = (A_j / B_j)^{α_j}
    let scales: Array1<f32> = (&a / &b)
        .iter()
        .zip(alpha_vec.iter())
        .map(|(r, alpha)| r.powf(*alpha))
        .collect();

    let x_scaled = x / &scales;
    let w_scaled = w * &scales;

    let x_q = uniform_symmetric_quantize(&x_scaled, 8, None, 1e-8);
    let w_q = uniform_symmetric_quantize(&w_scaled, 8, None, 1e-8);

    let x_dq = x_q.quantized.mapv(|v| v as f32) * x_q.scale[0];
    let w_dq = w_q.quantized.mapv(|v| v as f32) * w_q.scale[0];

    let original = x.dot(w);
    let quantized = x_dq.dot(&w_dq);

    let mse = calculate_mse_simple(&original, &quantized);
    let stats = format!("α∈[{:.2},{:.2}], μ={:.2}",
                       alpha_vec.iter().cloned().fold(f32::INFINITY, f32::min),
                       alpha_vec.iter().cloned().fold(0.0, f32::max),
                       alpha_vec.mean().unwrap());
    (mse, stats)
}

/// Matrix alpha approach (per-connection: input×output)
/// This allows different alpha for each weight connection!
fn test_matrix_alpha(x: &Array2<f32>, w: &Array2<f32>, alpha_matrix: &Array2<f32>) -> (f32, String) {
    assert_eq!(alpha_matrix.dim(), w.dim(), "Alpha matrix must match weight dimensions");

    // Per-element statistics
    // A_ij = max|X[:,i]| (max activation for input channel i)
    // B_ij = |W[i,j]| (weight magnitude for connection i→j)

    let a_per_input: Array1<f32> = x.map_axis(Axis(0), |col| {
        col.iter().map(|&v| v.abs()).fold(0.0f32, f32::max)
    });

    // For each connection (i,j), compute scaling with its own alpha
    // s_ij = (A_i / B_ij)^{α_ij}
    let mut w_scaled = w.clone();
    let mut x_scales = Array1::from_elem(x.ncols(), 1.0);

    // For simplicity, we'll use a per-output-channel approach but with matrix-aware averaging
    for j in 0..w.ncols() {
        let mut scale_product = 1.0f32;
        let mut count = 0;

        for i in 0..w.nrows() {
            let b_ij = w[(i, j)].abs().max(1e-8);
            let a_i = a_per_input[i];
            let alpha_ij = alpha_matrix[(i, j)];

            // s_ij = (A_i / B_ij)^{α_ij}
            let s_ij = (a_i / b_ij).powf(alpha_ij);
            scale_product *= s_ij;
            count += 1;
        }

        // Geometric mean of scales for this output channel
        x_scales[j] = scale_product.powf(1.0 / count as f32);
    }

    let x_scaled = x / &x_scales;
    let w_scaled = w * &x_scales;

    let x_q = uniform_symmetric_quantize(&x_scaled, 8, None, 1e-8);
    let w_q = uniform_symmetric_quantize(&w_scaled, 8, None, 1e-8);

    let x_dq = x_q.quantized.mapv(|v| v as f32) * x_q.scale[0];
    let w_dq = w_q.quantized.mapv(|v| v as f32) * w_q.scale[0];

    let original = x.dot(w);
    let quantized = x_dq.dot(&w_dq);

    let mse = calculate_mse_simple(&original, &quantized);
    let stats = format!("α∈[{:.2},{:.2}], μ={:.2}",
                       alpha_matrix.iter().cloned().fold(f32::INFINITY, f32::min),
                       alpha_matrix.iter().cloned().fold(0.0, f32::max),
                       alpha_matrix.mean().unwrap());
    (mse, stats)
}

/// 3D Tensor alpha: per-sample-connection (batch×input×output)
/// Ultimate granularity: each sample's connection can have different alpha!
fn test_tensor_alpha(x: &Array2<f32>, w: &Array2<f32>, alpha_tensor: &Array3<f32>) -> (f32, String) {
    let (batch_size, n_input) = x.dim();
    let (_, n_output) = w.dim();

    assert_eq!(alpha_tensor.dim(), (batch_size, n_input, n_output),
               "Alpha tensor must be (batch, input, output)");

    // For each sample b and output j, compute custom scaling
    let mut x_scales = Array2::from_elem((batch_size, n_output), 1.0);

    for b in 0..batch_size {
        for j in 0..n_output {
            let mut scale_product = 1.0f32;

            for i in 0..n_input {
                let a_bi = x[(b, i)].abs().max(1e-8);
                let b_ij = w[(i, j)].abs().max(1e-8);
                let alpha_bij = alpha_tensor[(b, i, j)];

                // s_bij = (A_bi / B_ij)^{α_bij}
                let s_bij = (a_bi / b_ij).powf(alpha_bij);
                scale_product *= s_bij;
            }

            // Geometric mean
            x_scales[(b, j)] = scale_product.powf(1.0 / n_input as f32);
        }
    }

    // Apply per-sample, per-output scaling (this is complex!)
    // For simplicity, average across batch
    let avg_scales: Array1<f32> = x_scales.mean_axis(Axis(0)).unwrap();

    let x_scaled = x / &avg_scales;
    let w_scaled = w * &avg_scales;

    let x_q = uniform_symmetric_quantize(&x_scaled, 8, None, 1e-8);
    let w_q = uniform_symmetric_quantize(&w_scaled, 8, None, 1e-8);

    let x_dq = x_q.quantized.mapv(|v| v as f32) * x_q.scale[0];
    let w_dq = w_q.quantized.mapv(|v| v as f32) * w_q.scale[0];

    let original = x.dot(w);
    let quantized = x_dq.dot(&w_dq);

    let mse = calculate_mse_simple(&original, &quantized);
    let stats = format!("α∈[{:.2},{:.2}], μ={:.2}",
                       alpha_tensor.iter().cloned().fold(f32::INFINITY, f32::min),
                       alpha_tensor.iter().cloned().fold(0.0, f32::max),
                       alpha_tensor.mean().unwrap());
    (mse, stats)
}

/// Optimize vector alpha (from previous experiment)
fn optimize_vector_alpha(x: &Array2<f32>, w: &Array2<f32>) -> Array1<f32> {
    let n_channels = w.ncols();
    let granularity = 10;
    let mut best_alpha = Array1::from_elem(n_channels, 0.5);

    let alpha_candidates: Vec<f32> = (0..=granularity)
        .map(|i| i as f32 / granularity as f32)
        .collect();

    for j in 0..n_channels {
        let mut best_mse = f32::INFINITY;
        let mut best_alpha_j = 0.5;

        for &alpha in &alpha_candidates {
            let mut test_alpha = best_alpha.clone();
            test_alpha[j] = alpha;

            let (mse, _) = test_vector_alpha(x, w, &test_alpha);

            if mse < best_mse {
                best_mse = mse;
                best_alpha_j = alpha;
            }
        }

        best_alpha[j] = best_alpha_j;
    }

    best_alpha
}

/// Optimize matrix alpha (greedy per connection)
fn optimize_matrix_alpha(x: &Array2<f32>, w: &Array2<f32>, sample_rate: f32) -> Array2<f32> {
    use rand::Rng;
    let mut rng = rand::thread_rng();

    let (n_input, n_output) = w.dim();
    let mut alpha_matrix = Array2::from_elem((n_input, n_output), 0.5);

    // Sample a subset of connections to optimize (full optimization too expensive)
    let total_connections = n_input * n_output;
    let sample_size = (total_connections as f32 * sample_rate) as usize;

    println!("  Optimizing {} of {} connections ({:.1}%)...",
             sample_size, total_connections, sample_rate * 100.0);

    for _ in 0..sample_size {
        let i = rng.gen_range(0..n_input);
        let j = rng.gen_range(0..n_output);

        // Find best alpha for this connection
        let candidates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        let mut best_mse = f32::INFINITY;
        let mut best_alpha = 0.5;

        for &alpha in &candidates {
            let mut test_matrix = alpha_matrix.clone();
            test_matrix[(i, j)] = alpha;

            let (mse, _) = test_matrix_alpha(x, w, &test_matrix);

            if mse < best_mse {
                best_mse = mse;
                best_alpha = alpha;
            }
        }

        alpha_matrix[(i, j)] = best_alpha;
    }

    alpha_matrix
}

fn main() {
    println!("=== TENSOR ALPHA HYPOTHESIS: Exploring Multi-Dimensional Alpha ===\n");

    // Generate test data
    let batch_size = 50;  // Smaller for tensor experiments
    let channels = 32;    // Smaller for computational feasibility
    let (x, w) = generate_channel_batch(batch_size, channels, channels,
                                        GenerationMode::GaussianMixed, Some(42));

    println!("Data: X = {}×{}, W = {}×{}\n", x.nrows(), x.ncols(), w.nrows(), w.ncols());

    let mut results = Vec::new();

    // 1. Scalar alpha (baseline)
    println!("1. SCALAR ALPHA (baseline)");
    let (mse_scalar, stats) = test_scalar_alpha(&x, &w, 0.5);
    println!("   MSE = {:.6} | {}", mse_scalar, stats);
    results.push(("Scalar", mse_scalar, 1, stats.clone()));

    // 2. Vector alpha (per-output-channel)
    println!("\n2. VECTOR ALPHA (per-output-channel)");
    print!("   Optimizing...");
    std::io::stdout().flush().unwrap();
    let opt_vector = optimize_vector_alpha(&x, &w);
    let (mse_vector, stats) = test_vector_alpha(&x, &w, &opt_vector);
    let improvement_v = ((mse_scalar - mse_vector) / mse_scalar) * 100.0;
    println!("\r   MSE = {:.6} | {} | Improvement: {:.1}%", mse_vector, stats, improvement_v);
    results.push(("Vector", mse_vector, channels, stats.clone()));

    // 3. Matrix alpha (per-connection)
    println!("\n3. MATRIX ALPHA (per-connection)");
    let opt_matrix = optimize_matrix_alpha(&x, &w, 0.05); // Sample 5% of connections
    let (mse_matrix, stats) = test_matrix_alpha(&x, &w, &opt_matrix);
    let improvement_m = ((mse_scalar - mse_matrix) / mse_scalar) * 100.0;
    println!("   MSE = {:.6} | {} | Improvement: {:.1}%", mse_matrix, stats, improvement_m);
    results.push(("Matrix", mse_matrix, channels * channels, stats.clone()));

    // 4. Random matrix alpha (sanity check)
    println!("\n4. RANDOM MATRIX ALPHA (sanity check)");
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let random_matrix = Array2::from_shape_fn((channels, channels), |_| rng.gen_range(0.0..1.0));
    let (mse_random_matrix, stats) = test_matrix_alpha(&x, &w, &random_matrix);
    println!("   MSE = {:.6} | {}", mse_random_matrix, stats);
    results.push(("Matrix (random)", mse_random_matrix, channels * channels, stats.clone()));

    // 5. Tensor alpha (per-sample-connection) - using random for demonstration
    println!("\n5. TENSOR ALPHA (per-sample-connection) - RANDOM SAMPLE");
    let random_tensor = Array3::from_shape_fn((batch_size, channels, channels),
                                              |_| rng.gen_range(0.0..1.0));
    let (mse_tensor, stats) = test_tensor_alpha(&x, &w, &random_tensor);
    println!("   MSE = {:.6} | {}", mse_tensor, stats);
    println!("   Note: Full tensor optimization omitted (computationally prohibitive)");
    results.push(("Tensor (random)", mse_tensor, batch_size * channels * channels, stats.clone()));

    // Summary table
    println!("\n=== SUMMARY TABLE ===");
    println!("{:<20} {:>12} {:>12} {:>15} {:>12}",
             "Approach", "MSE", "Improvement", "# Parameters", "Stats");
    println!("{}", "-".repeat(80));

    for (name, mse, params, stats) in &results {
        let improvement = ((mse_scalar - mse) / mse_scalar) * 100.0;
        println!("{:<20} {:>12.6} {:>11.1}% {:>15} {}",
                 name, mse, improvement, params, stats);
    }

    // Export results
    let mut file = File::create("tensor_alpha_results.csv").unwrap();
    writeln!(file, "approach,mse,improvement_pct,num_parameters,description").unwrap();
    for (name, mse, params, stats) in &results {
        let improvement = ((mse_scalar - mse) / mse_scalar) * 100.0;
        writeln!(file, "{},{},{},{},\"{}\"", name, mse, improvement, params, stats).unwrap();
    }

    println!("\n✓ Results exported to tensor_alpha_results.csv");

    // Final analysis
    println!("\n=== ANALYSIS ===");
    println!("Best MSE: {:.6} ({})",
             results.iter().map(|(_, mse, _, _)| mse).fold(f32::INFINITY, |a, &b| a.min(b)),
             results.iter().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0);

    let params_per_improvement = results.iter()
        .map(|(name, mse, params, _)| {
            let improvement = ((mse_scalar - mse) / mse_scalar) * 100.0;
            (name, improvement / *params as f32)
        })
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    println!("Best efficiency (improvement per parameter): {} ({:.6}%/param)",
             params_per_improvement.unwrap().0,
             params_per_improvement.unwrap().1);
}
