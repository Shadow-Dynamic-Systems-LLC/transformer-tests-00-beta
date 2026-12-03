//! SIMD-Optimized Kernels for SDS Quantization
//!
//! This module implements low-level kernels optimized for quantization operations,
//! following the SDS-KRN specification requirements:
//!
//! - §8: Mixed-precision GEMM with exact integer computation
//! - §9: 32-bit minimum accumulator width
//! - §10: SIMD must preserve grouping semantics
//! - §11: Determinism, exact decomposition, reconstruction correctness
//!
//! # Architecture
//!
//! ```text
//! dispatch::Dispatch
//!     ├── x86::avx2::Avx2Kernels  (when AVX2 detected)
//!     ├── x86::sse4::Sse4Kernels  (when SSE4.1 detected)
//!     └── scalar::ScalarKernels   (fallback)
//! ```
//!
//! # Usage
//!
//! ```rust,ignore
//! use sds_quantization::kernels::Dispatch;
//!
//! // Runtime dispatch to optimal implementation
//! let max_val = Dispatch::max_abs_f32(&data);
//! let dot = Dispatch::dot_i32(&a, &b);
//! ```

pub mod traits;
pub mod scalar;
pub mod dispatch;
pub mod ternary;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86;

// Re-export main dispatch interface
pub use dispatch::Dispatch;
pub use traits::*;
pub use ternary::{TernaryDispatch, TernaryLUT, TernaryDotI8, TernaryGemvI8};
