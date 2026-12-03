//! x86/x86_64 SIMD Kernel Implementations
//!
//! This module provides optimized kernels for Intel/AMD processors
//! using SSE4.1 and AVX2 instruction sets.

pub mod detect;
pub mod avx2;

pub use detect::{detect_simd_level, SimdLevel};
