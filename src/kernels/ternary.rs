//! Ternary GEMM kernels for low-bit inference
//!
//! Implements efficient ternary matrix operations per SDS-KRN §5 (bit-plane)
//! and §7 (LUT-GEMM).
//!
//! # Ternary Dot Product
//!
//! For ternary weights t ∈ {-1, 0, +1} and INT8 activations a:
//! ```text
//! dot(t, a) = Σ t_i * a_i = Σ(a where t=+1) - Σ(a where t=-1)
//! ```
//!
//! This reduces multiply-accumulate to masked addition/subtraction.
//!
//! # Accumulation Safety (SDS-ADD §5.2)
//!
//! For ternary × INT8: |Σ t_i * a_i| ≤ 127 * d
//! INT32 is safe for all d ≤ 2^24 (~16M dimensions).

use crate::ternary::TernaryTensor;

/// Ternary dot product with INT8 activations
///
/// Computes: Σ t_i * a_i where t ∈ {-1, 0, +1} and a ∈ [-128, 127]
pub trait TernaryDotI8 {
    /// Compute dot product of one row of ternary tensor with INT8 vector
    fn ternary_dot_i8(t: &TernaryTensor, row: usize, a: &[i8]) -> i32;
}

/// Ternary matrix-vector multiply
///
/// Computes: y = T @ x where T is ternary [rows, cols] and x is INT8 [cols]
pub trait TernaryGemvI8 {
    /// Matrix-vector multiply: y[i] = Σ_j T[i,j] * x[j]
    fn ternary_gemv_i8(t: &TernaryTensor, x: &[i8], out: &mut [i32]);
}

/// Scalar (reference) implementation of ternary kernels
pub struct TernaryScalarKernels;

impl TernaryDotI8 for TernaryScalarKernels {
    fn ternary_dot_i8(t: &TernaryTensor, row: usize, a: &[i8]) -> i32 {
        let cols = t.ncols();
        assert_eq!(a.len(), cols, "Activation length must match tensor columns");
        assert!(row < t.nrows(), "Row index out of bounds");

        let mut sum = 0i32;
        for j in 0..cols {
            let ternary = t.get(row, j);
            sum += ternary.to_i32() * (a[j] as i32);
        }
        sum
    }
}

impl TernaryGemvI8 for TernaryScalarKernels {
    fn ternary_gemv_i8(t: &TernaryTensor, x: &[i8], out: &mut [i32]) {
        let rows = t.nrows();
        let cols = t.ncols();
        assert_eq!(x.len(), cols, "Input length must match tensor columns");
        assert_eq!(out.len(), rows, "Output length must match tensor rows");

        for i in 0..rows {
            out[i] = TernaryScalarKernels::ternary_dot_i8(t, i, x);
        }
    }
}

/// Optimized ternary dot using bitwise operations
///
/// Instead of checking each ternary value, we use the bitplane encoding:
/// - mask[i] = 1 if t[i] ≠ 0
/// - sign[i] = 1 if t[i] = +1
///
/// dot = Σ(a where mask=1 and sign=1) - Σ(a where mask=1 and sign=0)
pub struct TernaryBitplaneKernels;

impl TernaryDotI8 for TernaryBitplaneKernels {
    fn ternary_dot_i8(t: &TernaryTensor, row: usize, a: &[i8]) -> i32 {
        let cols = t.ncols();
        assert_eq!(a.len(), cols, "Activation length must match tensor columns");
        assert!(row < t.nrows(), "Row index out of bounds");

        let (mask_bytes, bit_offset) = t.row_mask_bytes(row);
        let (sign_bytes, _) = t.row_sign_bytes(row);

        let mut sum_pos = 0i32;
        let mut sum_neg = 0i32;

        for (j, &a_j) in a.iter().enumerate().take(cols) {
            // Rows are bit-packed contiguously: element j of this row lives
            // at slice bit `bit_offset + j` (rows need not be byte-aligned).
            let bit = bit_offset + j;
            let byte_idx = bit / 8;
            let bit_idx = bit % 8;

            let m = (mask_bytes[byte_idx] >> bit_idx) & 1;
            if m == 1 {
                let s = (sign_bytes[byte_idx] >> bit_idx) & 1;
                if s == 1 {
                    sum_pos += a_j as i32;
                } else {
                    sum_neg += a_j as i32;
                }
            }
        }

        sum_pos - sum_neg
    }
}

impl TernaryGemvI8 for TernaryBitplaneKernels {
    fn ternary_gemv_i8(t: &TernaryTensor, x: &[i8], out: &mut [i32]) {
        let rows = t.nrows();
        let cols = t.ncols();
        assert_eq!(x.len(), cols, "Input length must match tensor columns");
        assert_eq!(out.len(), rows, "Output length must match tensor rows");

        for i in 0..rows {
            out[i] = TernaryBitplaneKernels::ternary_dot_i8(t, i, x);
        }
    }
}

/// LUT-GEMM for ternary weights (SDS-KRN §7)
///
/// Precomputes partial sums for groups of ternary weights.
/// For group_size=4: 3^4 = 81 possible ternary combinations.
///
/// Trade-off: More memory for LUT, but reduces per-element computation.
pub struct TernaryLUT {
    /// Lookup table: LUT[pack_index] = partial sum for this ternary combination
    table: Vec<i32>,
    /// Number of ternary values per group
    group_size: usize,
}

impl TernaryLUT {
    /// Build LUT for a group of activations
    ///
    /// # Arguments
    /// * `activations` - INT8 activation values for this group
    /// * `group_size` - Number of elements per group (typically 4)
    ///
    /// # Returns
    /// LUT with 3^group_size entries
    pub fn build(activations: &[i8], group_size: usize) -> Self {
        assert!(group_size <= 8, "Group size too large");
        assert_eq!(activations.len(), group_size, "Activation length must match group size");

        let num_entries = 3usize.pow(group_size as u32);
        let mut table = vec![0i32; num_entries];

        // For each possible ternary combination
        for idx in 0..num_entries {
            let mut sum = 0i32;
            let mut remaining = idx;

            for i in 0..group_size {
                // Decode ternary value: 0 -> -1, 1 -> 0, 2 -> +1
                let t = (remaining % 3) as i32 - 1;
                remaining /= 3;
                sum += t * (activations[i] as i32);
            }

            table[idx] = sum;
        }

        Self { table, group_size }
    }

    /// Lookup partial sum for a packed ternary group
    ///
    /// Pack index is computed as: Σ (t_i + 1) * 3^i
    /// where t_i ∈ {-1, 0, +1}
    pub fn lookup(&self, pack_index: usize) -> i32 {
        self.table[pack_index]
    }

    /// Compute pack index from ternary values
    pub fn pack_ternary(values: &[i8]) -> usize {
        let mut idx = 0usize;
        let mut multiplier = 1usize;
        for &t in values {
            let shifted = (t + 1) as usize; // -1 -> 0, 0 -> 1, +1 -> 2
            idx += shifted * multiplier;
            multiplier *= 3;
        }
        idx
    }

    /// Get group size
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Get number of LUT entries
    pub fn num_entries(&self) -> usize {
        self.table.len()
    }
}

/// Ternary GEMV using LUT acceleration
pub fn ternary_gemv_lut(
    t: &TernaryTensor,
    x: &[i8],
    out: &mut [i32],
    group_size: usize,
) {
    let rows = t.nrows();
    let cols = t.ncols();
    assert_eq!(x.len(), cols, "Input length must match tensor columns");
    assert_eq!(out.len(), rows, "Output length must match tensor rows");

    // Number of complete groups
    let num_groups = cols / group_size;
    let _remainder = cols % group_size;

    // Build LUTs for each group of activations
    let luts: Vec<TernaryLUT> = (0..num_groups)
        .map(|g| {
            let start = g * group_size;
            let end = start + group_size;
            TernaryLUT::build(&x[start..end], group_size)
        })
        .collect();

    // Process each row
    for i in 0..rows {
        let mut sum = 0i32;

        // Process complete groups using LUT
        for (g, lut) in luts.iter().enumerate() {
            // Extract ternary values for this group
            let start = g * group_size;
            let mut pack_idx = 0usize;
            let mut multiplier = 1usize;

            for j in 0..group_size {
                let ternary = t.get(i, start + j);
                let shifted = (ternary.to_i8() + 1) as usize;
                pack_idx += shifted * multiplier;
                multiplier *= 3;
            }

            sum += lut.lookup(pack_idx);
        }

        // Handle remainder with scalar
        let remainder_start = num_groups * group_size;
        for j in remainder_start..cols {
            let ternary = t.get(i, j);
            sum += ternary.to_i32() * (x[j] as i32);
        }

        out[i] = sum;
    }
}

/// Dispatch to best available ternary kernel
pub struct TernaryDispatch;

impl TernaryDispatch {
    /// Ternary dot product with INT8 activations
    pub fn ternary_dot_i8(t: &TernaryTensor, row: usize, a: &[i8]) -> i32 {
        // Use bitplane kernel (slightly faster than scalar for large vectors)
        TernaryBitplaneKernels::ternary_dot_i8(t, row, a)
    }

    /// Ternary matrix-vector multiply
    pub fn ternary_gemv_i8(t: &TernaryTensor, x: &[i8], out: &mut [i32]) {
        // For small matrices, use scalar
        // For larger matrices, LUT might be beneficial but adds complexity
        TernaryBitplaneKernels::ternary_gemv_i8(t, x, out)
    }

    /// Ternary GEMV with LUT acceleration (for batch inference)
    pub fn ternary_gemv_lut(t: &TernaryTensor, x: &[i8], out: &mut [i32], group_size: usize) {
        ternary_gemv_lut(t, x, out, group_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::ternary_a_quantize;
    use ndarray::array;

    #[test]
    fn test_scalar_dot_basic() {
        let weights = array![
            [1.0, -1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0, -1.0],
        ];
        let t = ternary_a_quantize(&weights);

        // Activations: [10, 20, 30, 40]
        let a: Vec<i8> = vec![10, 20, 30, 40];

        // Row 0: 1*10 + (-1)*20 + 0*30 + 1*40 = 10 - 20 + 0 + 40 = 30
        let dot0 = TernaryScalarKernels::ternary_dot_i8(&t, 0, &a);
        assert_eq!(dot0, 30);

        // Row 1: (-1)*10 + 0*20 + 1*30 + (-1)*40 = -10 + 0 + 30 - 40 = -20
        let dot1 = TernaryScalarKernels::ternary_dot_i8(&t, 1, &a);
        assert_eq!(dot1, -20);
    }

    #[test]
    fn test_bitplane_matches_scalar_unaligned_rows() {
        // Regression: with cols % 8 != 0, rows start mid-byte and the
        // bitplane kernel used to read the wrong bits entirely.
        for cols in [3usize, 4, 5, 7, 9, 13] {
            let weights = ndarray::Array2::from_shape_fn((6, cols), |(i, j)| {
                ((i * 31 + j * 17) as f32 * 0.37).sin()
            });
            let t = ternary_a_quantize(&weights);
            let a: Vec<i8> = (0..cols).map(|j| (j as i8 % 7) - 3).collect();

            for row in 0..6 {
                let expected = TernaryScalarKernels::ternary_dot_i8(&t, row, &a);
                let actual = TernaryBitplaneKernels::ternary_dot_i8(&t, row, &a);
                assert_eq!(
                    actual, expected,
                    "bitplane mismatch at cols={}, row={}",
                    cols, row
                );
            }
        }
    }

    #[test]
    fn test_bitplane_matches_scalar() {
        let weights = ndarray::Array2::from_shape_fn((10, 64), |(i, j)| {
            ((i + j) as f32 * 0.1).sin()
        });
        let t = ternary_a_quantize(&weights);

        let a: Vec<i8> = (0..64).map(|i| (i % 127) as i8 - 64).collect();

        for row in 0..10 {
            let scalar = TernaryScalarKernels::ternary_dot_i8(&t, row, &a);
            let bitplane = TernaryBitplaneKernels::ternary_dot_i8(&t, row, &a);
            assert_eq!(scalar, bitplane, "Row {} mismatch", row);
        }
    }

    #[test]
    fn test_gemv_basic() {
        let weights = array![
            [1.0, -1.0],
            [0.0, 1.0],
            [-1.0, -1.0],
        ];
        let t = ternary_a_quantize(&weights);

        let x: Vec<i8> = vec![10, 20];
        let mut out = vec![0i32; 3];

        TernaryScalarKernels::ternary_gemv_i8(&t, &x, &mut out);

        // Row 0: 1*10 + (-1)*20 = -10
        // Row 1: 0*10 + 1*20 = 20
        // Row 2: (-1)*10 + (-1)*20 = -30
        assert_eq!(out[0], -10);
        assert_eq!(out[1], 20);
        assert_eq!(out[2], -30);
    }

    #[test]
    fn test_lut_build() {
        let activations: Vec<i8> = vec![10, 20, 30, 40];
        let lut = TernaryLUT::build(&activations, 4);

        // 3^4 = 81 entries
        assert_eq!(lut.num_entries(), 81);

        // Pack index for all +1: (2,2,2,2) in base-3 = 2 + 6 + 18 + 54 = 80
        let pack_all_pos = TernaryLUT::pack_ternary(&[1, 1, 1, 1]);
        assert_eq!(pack_all_pos, 80);

        // Sum for all +1: 10 + 20 + 30 + 40 = 100
        assert_eq!(lut.lookup(pack_all_pos), 100);

        // Pack index for all -1: (0,0,0,0) in base-3 = 0
        let pack_all_neg = TernaryLUT::pack_ternary(&[-1, -1, -1, -1]);
        assert_eq!(pack_all_neg, 0);

        // Sum for all -1: -10 - 20 - 30 - 40 = -100
        assert_eq!(lut.lookup(pack_all_neg), -100);

        // Pack index for all 0: (1,1,1,1) in base-3 = 1 + 3 + 9 + 27 = 40
        let pack_all_zero = TernaryLUT::pack_ternary(&[0, 0, 0, 0]);
        assert_eq!(pack_all_zero, 40);

        // Sum for all 0: 0
        assert_eq!(lut.lookup(pack_all_zero), 0);
    }

    #[test]
    fn test_lut_gemv_matches_scalar() {
        let weights = ndarray::Array2::from_shape_fn((8, 16), |(i, j)| {
            ((i * j) as f32 * 0.3).sin()
        });
        let t = ternary_a_quantize(&weights);

        let x: Vec<i8> = (0..16).map(|i| (i * 7 % 127) as i8 - 64).collect();

        let mut out_scalar = vec![0i32; 8];
        let mut out_lut = vec![0i32; 8];

        TernaryScalarKernels::ternary_gemv_i8(&t, &x, &mut out_scalar);
        ternary_gemv_lut(&t, &x, &mut out_lut, 4);

        assert_eq!(out_scalar, out_lut);
    }

    #[test]
    fn test_dispatch() {
        let weights = ndarray::Array2::from_shape_fn((4, 32), |(i, j)| {
            ((i + j) as f32 * 0.2).cos()
        });
        let t = ternary_a_quantize(&weights);

        let x: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();

        // Test dot product
        let dot = TernaryDispatch::ternary_dot_i8(&t, 0, &x);
        let expected = TernaryScalarKernels::ternary_dot_i8(&t, 0, &x);
        assert_eq!(dot, expected);

        // Test GEMV
        let mut out = vec![0i32; 4];
        TernaryDispatch::ternary_gemv_i8(&t, &x, &mut out);

        let mut out_expected = vec![0i32; 4];
        TernaryScalarKernels::ternary_gemv_i8(&t, &x, &mut out_expected);

        assert_eq!(out, out_expected);
    }

    #[test]
    fn test_accumulation_range() {
        // Verify INT32 is sufficient for large dimensions
        // Max: 127 * d where d = dimension
        // INT32 max: 2^31 - 1 ≈ 2.1 billion
        // Safe for d up to ~16 million

        let d = 1024;
        let weights = ndarray::Array2::from_shape_fn((1, d), |(_, j)| {
            if j % 2 == 0 { 1.0 } else { -1.0 }
        });
        let t = ternary_a_quantize(&weights);

        // Max activations
        let x: Vec<i8> = vec![127; d];

        let dot = TernaryDispatch::ternary_dot_i8(&t, 0, &x);

        // Half positive, half negative: should be 0
        assert_eq!(dot, 0);
    }
}
