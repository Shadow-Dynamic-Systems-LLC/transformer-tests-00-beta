# Dimensionality Analysis

## Overview
Tests scalar vs vector vs matrix vs tensor alpha formulations.

## Files
- `tensor_alpha_hypothesis.rs` - Rust implementation
- `tensor_alpha_results.csv` - Comparison results

## Key Results
- Vector: 57.3% improvement (optimal)
- Matrix: Only 8.4% improvement (over-parameterized)
- Tensor: Only 1.8% improvement (prohibitive)

Vector alpha is the sweet spot!

