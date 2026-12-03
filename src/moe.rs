//! Sparse Mixture-of-Experts (MoE) FFN layer
//!
//! Implements top-k expert routing and sparse FFN computation as used in
//! Gemma 4 and other MoE transformer architectures.
//!
//! # Architecture
//!
//! For each token:
//! 1. Router computes logits: `x @ W_router.T` → `[n_experts]`
//! 2. Softmax over experts → routing probabilities
//! 3. Select top-k experts by probability
//! 4. Compute gated SiLU FFN for each selected expert
//! 5. Weighted sum of expert outputs
//!
//! # Expert FFN
//!
//! Each expert applies a gated FFN:
//! ```text
//! gate_val = x @ gate_proj.T       [1, intermediate]
//! up_val   = x @ up_proj.T         [1, intermediate]
//! hidden   = silu(gate_val) * up_val
//! output   = hidden @ down_proj.T  [1, hidden]
//! ```

use ndarray::{Array2, Axis};

// ============================================================================
// Router
// ============================================================================

/// Linear router that maps hidden states to expert selection probabilities.
///
/// Computes `softmax(x @ W.T)` and returns the top-k experts and their weights.
pub struct MoeRouter {
    /// Router weight matrix [n_experts, hidden_size]
    pub weights: Array2<f32>,
}

impl MoeRouter {
    /// Create a router from pre-trained weight matrix `[n_experts, hidden_size]`.
    pub fn new(weights: Array2<f32>) -> Self {
        Self { weights }
    }

    /// Number of experts this router can dispatch to.
    pub fn n_experts(&self) -> usize {
        self.weights.nrows()
    }

    /// Route a batch of tokens to the top-k experts.
    ///
    /// # Arguments
    /// * `x`     - Input activations `[batch, hidden_size]`
    /// * `top_k` - Number of experts to select per token
    ///
    /// # Returns
    /// `(indices, scores)` where each has length `batch` and each element
    /// has length `top_k`. Indices are sorted descending by score.
    /// Scores are the softmax probabilities for the selected experts.
    pub fn route(&self, x: &Array2<f32>, top_k: usize) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
        let batch = x.nrows();
        // logits: [batch, n_experts] = x @ weights.T
        let logits = x.dot(&self.weights.t());

        let mut all_indices = Vec::with_capacity(batch);
        let mut all_scores = Vec::with_capacity(batch);

        for i in 0..batch {
            let row = logits.row(i);
            let probs = softmax(row.as_slice().unwrap());

            // Collect (score, index), sort descending by score, stable (ties → lower index first)
            let mut scored: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let k = top_k.min(scored.len());
            let indices: Vec<usize> = scored[..k].iter().map(|(idx, _)| *idx).collect();
            let scores: Vec<f32> = scored[..k].iter().map(|(_, s)| *s).collect();

            all_indices.push(indices);
            all_scores.push(scores);
        }

        (all_indices, all_scores)
    }
}

/// Numerically-stable softmax over a 1-D slice.
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|&e| e / sum).collect()
}

// ============================================================================
// Expert
// ============================================================================

/// A single MoE expert: a gated SiLU FFN.
///
/// Computes: `down_proj(silu(gate_proj(x)) * up_proj(x))`
pub struct MoeExpert {
    /// Gate projection [moe_intermediate_size, hidden_size]
    pub gate_proj: Array2<f32>,
    /// Up projection [moe_intermediate_size, hidden_size]
    pub up_proj: Array2<f32>,
    /// Down projection [hidden_size, moe_intermediate_size]
    pub down_proj: Array2<f32>,
}

impl MoeExpert {
    /// Create an expert from its three weight matrices.
    pub fn new(gate_proj: Array2<f32>, up_proj: Array2<f32>, down_proj: Array2<f32>) -> Self {
        Self { gate_proj, up_proj, down_proj }
    }

    /// Forward pass for a single token.
    ///
    /// # Arguments
    /// * `x` - Input `[1, hidden_size]`
    ///
    /// # Returns
    /// Output `[1, hidden_size]`
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        // gate_val = x @ gate_proj.T  → [1, intermediate]
        let gate_val = x.dot(&self.gate_proj.t());
        // up_val   = x @ up_proj.T    → [1, intermediate]
        let up_val = x.dot(&self.up_proj.t());

        // hidden = silu(gate_val) * up_val
        let hidden = gate_val.mapv(silu) * up_val;

        // output = hidden @ down_proj.T  → [1, hidden]
        hidden.dot(&self.down_proj.t())
    }

    /// Hidden size this expert operates on.
    pub fn hidden_size(&self) -> usize {
        self.gate_proj.ncols()
    }

    /// Intermediate (expert FFN) dimension.
    pub fn intermediate_size(&self) -> usize {
        self.gate_proj.nrows()
    }
}

/// SiLU (Sigmoid Linear Unit): `x * sigmoid(x)`.
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ============================================================================
// MoeSparseFFN
// ============================================================================

/// Sparse Mixture-of-Experts FFN layer.
///
/// Routes each token to its top-k experts, computes their outputs, and
/// returns the softmax-weighted sum.
pub struct MoeSparseFFN {
    pub router: MoeRouter,
    pub experts: Vec<MoeExpert>,
    pub top_k: usize,
    pub hidden_size: usize,
}

impl MoeSparseFFN {
    /// Construct from a router, expert list, and top-k value.
    ///
    /// # Panics
    /// Panics if `experts` is empty or if `top_k > experts.len()`.
    pub fn new(router: MoeRouter, experts: Vec<MoeExpert>, top_k: usize) -> Self {
        assert!(!experts.is_empty(), "MoeSparseFFN requires at least one expert");
        assert!(top_k <= experts.len(), "top_k cannot exceed n_experts");
        let hidden_size = experts[0].hidden_size();
        Self { router, experts, top_k, hidden_size }
    }

    /// Forward pass for a sequence of tokens.
    ///
    /// # Arguments
    /// * `x` - Input `[seq_len, hidden_size]`
    ///
    /// # Returns
    /// Output `[seq_len, hidden_size]`
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let seq_len = x.nrows();
        let (indices, scores) = self.router.route(x, self.top_k);

        let mut out = Array2::zeros((seq_len, self.hidden_size));

        for (token_idx, (expert_indices, expert_scores)) in
            indices.iter().zip(scores.iter()).enumerate()
        {
            // Extract the single-token row as a [1, hidden] view
            let token_row = x.row(token_idx);
            let token_view =
                token_row.view().insert_axis(Axis(0)).into_owned();

            for (&expert_idx, &weight) in expert_indices.iter().zip(expert_scores.iter()) {
                let expert_out = self.experts[expert_idx].forward(&token_view);
                let mut out_row = out.row_mut(token_idx);
                out_row.scaled_add(weight, &expert_out.row(0));
            }
        }

        out
    }

    /// Total number of experts.
    pub fn n_experts(&self) -> usize {
        self.experts.len()
    }

    /// Number of experts selected per token.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Hidden (model) dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_softmax_sums_to_one() {
        let logits = vec![1.0f32, 2.0, 3.0, 0.5];
        let probs = softmax(&logits);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_softmax_all_positive() {
        let probs = softmax(&[0.0, 0.0, 0.0]);
        for p in probs {
            assert!(p > 0.0);
        }
    }

    #[test]
    fn test_silu_at_zero() {
        // silu(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
        assert!((silu(0.0)).abs() < 1e-7);
    }

    #[test]
    fn test_silu_positive_monotonic() {
        assert!(silu(1.0) > silu(0.0));
        assert!(silu(2.0) > silu(1.0));
    }
}
