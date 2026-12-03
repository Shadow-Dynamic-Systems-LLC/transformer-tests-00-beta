//! Runtime CPU Feature Detection
//!
//! Detects SIMD capabilities at runtime using `is_x86_feature_detected!`
//! and caches the result for efficient subsequent lookups.
//!
//! Thread-safe: multiple threads may detect simultaneously, all converge
//! to the same result.

use std::sync::atomic::{AtomicU8, Ordering};

/// Detected SIMD capability level
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SimdLevel {
    /// No SIMD, use scalar fallback
    Scalar = 0,
    /// SSE4.1 available (128-bit vectors)
    Sse4 = 1,
    /// AVX2 available (256-bit vectors, includes SSE4.1)
    Avx2 = 2,
}

impl SimdLevel {
    /// Returns true if AVX2 is available
    #[inline]
    pub fn has_avx2(self) -> bool {
        self == SimdLevel::Avx2
    }

    /// Returns true if at least SSE4.1 is available
    #[inline]
    pub fn has_sse4(self) -> bool {
        matches!(self, SimdLevel::Sse4 | SimdLevel::Avx2)
    }

    /// Get human-readable name
    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Sse4 => "sse4.1",
            SimdLevel::Avx2 => "avx2",
        }
    }
}

/// Sentinel value indicating detection hasn't occurred yet
const UNDETECTED: u8 = 0xFF;

/// Cached detection result
static DETECTED_LEVEL: AtomicU8 = AtomicU8::new(UNDETECTED);

/// Detect and cache SIMD capability level
///
/// This function is thread-safe. Multiple threads may call it concurrently;
/// all will converge to the same cached result.
///
/// # Example
///
/// ```rust,ignore
/// use sds_quantization::kernels::x86::detect_simd_level;
///
/// let level = detect_simd_level();
/// println!("SIMD level: {:?}", level);
/// ```
#[inline]
pub fn detect_simd_level() -> SimdLevel {
    let cached = DETECTED_LEVEL.load(Ordering::Relaxed);
    if cached != UNDETECTED {
        // Safety: SimdLevel repr(u8) with values 0, 1, 2
        return unsafe { std::mem::transmute::<u8, SimdLevel>(cached) };
    }

    let level = detect_simd_level_uncached();
    DETECTED_LEVEL.store(level as u8, Ordering::Relaxed);
    level
}

/// Perform actual CPU feature detection (not cached)
fn detect_simd_level_uncached() -> SimdLevel {
    // Check in order of preference (highest first)
    if is_x86_feature_detected!("avx2") {
        SimdLevel::Avx2
    } else if is_x86_feature_detected!("sse4.1") {
        SimdLevel::Sse4
    } else {
        SimdLevel::Scalar
    }
}

/// Force re-detection (for testing purposes only)
#[cfg(test)]
pub fn reset_detection() {
    DETECTED_LEVEL.store(UNDETECTED, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detection_caching() {
        reset_detection();

        // First call should detect
        let level1 = detect_simd_level();

        // Subsequent calls should return cached value
        let level2 = detect_simd_level();
        let level3 = detect_simd_level();

        assert_eq!(level1, level2);
        assert_eq!(level2, level3);
    }

    #[test]
    fn test_simd_level_methods() {
        let scalar = SimdLevel::Scalar;
        let sse4 = SimdLevel::Sse4;
        let avx2 = SimdLevel::Avx2;

        assert!(!scalar.has_avx2());
        assert!(!scalar.has_sse4());

        assert!(!sse4.has_avx2());
        assert!(sse4.has_sse4());

        assert!(avx2.has_avx2());
        assert!(avx2.has_sse4());
    }

    #[test]
    fn test_simd_level_names() {
        assert_eq!(SimdLevel::Scalar.name(), "scalar");
        assert_eq!(SimdLevel::Sse4.name(), "sse4.1");
        assert_eq!(SimdLevel::Avx2.name(), "avx2");
    }

    #[test]
    fn test_detected_level_is_valid() {
        let level = detect_simd_level();

        // On any modern x86 CPU, we should have at least SSE4.1
        // But we don't assert this since CI might run on older hardware
        println!("Detected SIMD level: {:?} ({})", level, level.name());

        // Just verify it's a valid level
        assert!(matches!(
            level,
            SimdLevel::Scalar | SimdLevel::Sse4 | SimdLevel::Avx2
        ));
    }
}
