//! MLX affine group quantization (`mx.quantize` layout) reader.
//!
//! A quantized `Linear`/`Embedding` is stored as three tensors:
//! `<name>.weight` (`U32`, `[rows, cols * bits / 32]`), `<name>.scales` and
//! `<name>.biases` (`F16`/`BF16`, `[rows, cols / group_size]`). Codes are
//! packed little-endian along the last axis, lowest bits first, and
//! dequantize as `w = scale[g] * q + bias[g]` with `g = col / group_size`.
//!
//! Bonsai packs scale-only binary/ternary weights into this layout: binary
//! uses `scale = 2*s_g, bias = -s_g` (q ∈ {0,1} → ±s_g); ternary uses
//! `scale = s_g, bias = -s_g` (q ∈ {0,1,2} → {-s_g, 0, +s_g}).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ndarray::Array2;

use crate::safetensors::{bytes_to_f32_vec_pub, read_header_pub, read_tensor_bytes_pub, Dtype};
use crate::weight_loader::LoadError;

/// `config.json` → `"quantization": {"group_size": .., "bits": ..}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlxQuantConfig {
    pub group_size: usize,
    pub bits: u32,
}

impl MlxQuantConfig {
    pub fn from_config_json(json: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let q = v
            .get("quantization")
            .ok_or("config.json has no `quantization` block")?;
        let get = |k: &str| {
            q.get(k)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| format!("quantization.{k} missing"))
        };
        Ok(Self {
            group_size: get("group_size")? as usize,
            bits: get("bits")? as u32,
        })
    }
}

/// One quantized matrix with its raw codes and per-group affine parameters.
#[derive(Debug, Clone)]
pub struct MlxQuantTensor {
    /// Raw codes in `0..2^bits`, shape `[rows, cols]`.
    pub codes: Array2<u8>,
    /// `[rows, cols / group_size]`
    pub scales: Array2<f32>,
    /// `[rows, cols / group_size]`
    pub biases: Array2<f32>,
    pub bits: u32,
    pub group_size: usize,
}

impl MlxQuantTensor {
    pub fn rows(&self) -> usize {
        self.codes.nrows()
    }

    pub fn cols(&self) -> usize {
        self.codes.ncols()
    }

    /// `w = scale * q + bias`, materialised as f32 `[rows, cols]`.
    pub fn dequantize(&self) -> Array2<f32> {
        let g = self.group_size;
        let mut out = Array2::zeros(self.codes.dim());
        for (r, row) in self.codes.outer_iter().enumerate() {
            for (c, &q) in row.iter().enumerate() {
                out[[r, c]] = self.scales[[r, c / g]] * q as f32 + self.biases[[r, c / g]];
            }
        }
        out
    }
}

/// Decode little-endian bit-packed codes. `packed` is row-major
/// `[rows, cols * bits / 32]`.
pub fn unpack_codes(packed: &[u32], rows: usize, cols: usize, bits: u32) -> Array2<u8> {
    assert!(
        (1..=8).contains(&bits) && 32 % bits == 0,
        "unsupported bits {bits}"
    );
    let per_word = (32 / bits) as usize;
    let words_per_row = cols / per_word;
    assert_eq!(
        cols % per_word,
        0,
        "cols {cols} not a multiple of {per_word}"
    );
    assert_eq!(packed.len(), rows * words_per_row, "packed length mismatch");
    let mask = ((1u64 << bits) - 1) as u32;
    let mut codes = Array2::<u8>::zeros((rows, cols));
    for r in 0..rows {
        let row_words = &packed[r * words_per_row..(r + 1) * words_per_row];
        let mut c = 0;
        for &word in row_words {
            for i in 0..per_word {
                codes[[r, c]] = ((word >> (i as u32 * bits)) & mask) as u8;
                c += 1;
            }
        }
    }
    codes
}

/// Pack codes the way MLX does (inverse of [`unpack_codes`]); used by tests and
/// for writing fixtures.
pub fn pack_codes(codes: &Array2<u8>, bits: u32) -> Vec<u32> {
    let per_word = (32 / bits) as usize;
    let (rows, cols) = codes.dim();
    let mut out = Vec::with_capacity(rows * cols / per_word);
    for row in codes.outer_iter() {
        for chunk in row.as_slice().unwrap().chunks(per_word) {
            let mut word = 0u32;
            for (i, &q) in chunk.iter().enumerate() {
                word |= (q as u32) << (i as u32 * bits);
            }
            out.push(word);
        }
    }
    out
}

/// Names of the quantized matrices in a safetensors header (those with a
/// sibling `.scales`), sorted.
pub fn quantized_tensor_names(
    header: &HashMap<String, crate::safetensors::TensorInfo>,
) -> Vec<String> {
    let mut names: Vec<String> = header
        .keys()
        .filter_map(|k| k.strip_suffix(".scales").map(str::to_string))
        .filter(|base| header.contains_key(&format!("{base}.weight")))
        .collect();
    names.sort();
    names
}

/// Load `<base>.weight/.scales/.biases` from one safetensors file.
pub fn load_quantized(
    path: &Path,
    base: &str,
    cfg: MlxQuantConfig,
) -> Result<MlxQuantTensor, LoadError> {
    let (header, data_start) = read_header_pub(path)?;
    let mut file = fs::File::open(path)?;
    let get = |suffix: &str| {
        header
            .get(&format!("{base}.{suffix}"))
            .ok_or_else(|| LoadError::MissingWeight(format!("{base}.{suffix}")))
    };
    let w = get("weight")?;
    let s = get("scales")?;
    let b = get("biases")?;
    if w.dtype != Dtype::U32 || w.shape.len() != 2 {
        return Err(LoadError::UnsupportedFormat(format!(
            "{base}.weight must be 2-D U32, got {:?} {:?}",
            w.dtype, w.shape
        )));
    }
    let rows = w.shape[0];
    let per_word = (32 / cfg.bits) as usize;
    let cols = w.shape[1] * per_word;
    let groups = cols / cfg.group_size;
    if s.shape != vec![rows, groups] || b.shape != vec![rows, groups] {
        return Err(LoadError::ShapeMismatch {
            name: format!("{base}.scales"),
            expected: vec![rows, groups],
            found: s.shape.clone(),
        });
    }

    let bytes = read_tensor_bytes_pub(&mut file, w, data_start)?;
    let packed: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let codes = unpack_codes(&packed, rows, cols, cfg.bits);

    let mut load_f32 = |info: &crate::safetensors::TensorInfo| -> Result<Array2<f32>, LoadError> {
        let bytes = read_tensor_bytes_pub(&mut file, info, data_start)?;
        let v = bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;
        Array2::from_shape_vec((rows, groups), v)
            .map_err(|e| LoadError::UnsupportedFormat(e.to_string()))
    };
    let scales = load_f32(s)?;
    let biases = load_f32(b)?;

    Ok(MlxQuantTensor {
        codes,
        scales,
        biases,
        bits: cfg.bits,
        group_size: cfg.group_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn pack_unpack_roundtrip_1_and_2_bits() {
        for bits in [1u32, 2] {
            let cols = 64;
            let codes =
                Array2::from_shape_fn((3, cols), |(r, c)| ((r * 7 + c * 3) % (1 << bits)) as u8);
            let packed = pack_codes(&codes, bits);
            assert_eq!(packed.len(), 3 * cols * bits as usize / 32);
            assert_eq!(unpack_codes(&packed, 3, cols, bits), codes);
        }
    }

    #[test]
    fn unpack_is_little_endian_lowest_bits_first() {
        // word 0b...0110 with bits=1 → codes [0,1,1,0,...]
        let codes = unpack_codes(&[0b0110], 1, 32, 1);
        assert_eq!(&codes.row(0).to_vec()[..4], &[0, 1, 1, 0]);
        // bits=2: 0b1110_0100 → [0,1,2,3]
        let codes = unpack_codes(&[0b1110_0100], 1, 16, 2);
        assert_eq!(&codes.row(0).to_vec()[..4], &[0, 1, 2, 3]);
    }

    #[test]
    fn dequantize_binary_bonsai_convention() {
        // scale = 2*s_g, bias = -s_g → q=0 → -s_g, q=1 → +s_g
        let t = MlxQuantTensor {
            codes: array![[0u8, 1, 1, 0]],
            scales: array![[2.0f32]],
            biases: array![[-1.0f32]],
            bits: 1,
            group_size: 4,
        };
        assert_eq!(t.dequantize(), array![[-1.0f32, 1.0, 1.0, -1.0]]);
    }

    #[test]
    fn config_parses_quantization_block() {
        let cfg =
            MlxQuantConfig::from_config_json(r#"{"quantization":{"group_size":128,"bits":1}}"#)
                .unwrap();
        assert_eq!(
            cfg,
            MlxQuantConfig {
                group_size: 128,
                bits: 1
            }
        );
        assert!(MlxQuantConfig::from_config_json("{}").is_err());
    }
}
