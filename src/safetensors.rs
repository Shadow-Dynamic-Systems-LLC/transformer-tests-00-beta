//! SafeTensors format loader
//!
//! Implements the [SafeTensors](https://github.com/huggingface/safetensors) binary format
//! used by Hugging Face models.
//!
//! # Format
//! ```text
//! [8 bytes: LE u64 header_len] [header_len bytes: JSON] [tensor data bytes...]
//! ```
//!
//! The JSON header maps tensor names to metadata:
//! ```json
//! {
//!   "__metadata__": { ... },
//!   "model.embed_tokens.weight": {
//!     "dtype": "BF16",
//!     "shape": [262144, 2816],
//!     "data_offsets": [0, 1476395008]
//!   }
//! }
//! ```
//!
//! # Sharded Models
//! Large models split weights across multiple `.safetensors` files with a
//! `model.safetensors.index.json` that maps tensor names to shard filenames.
//!
//! # Usage
//! ```no_run
//! use std::path::Path;
//! use sds_quantization::safetensors::SafetensorsLoader;
//!
//! // Single file
//! let container = SafetensorsLoader::load_file(Path::new("model.safetensors")).unwrap();
//!
//! // Sharded directory (auto-detects index or single file)
//! let container = SafetensorsLoader::load_dir(Path::new("./gemma-4/")).unwrap();
//! ```

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2};
use serde_json::Value;

use crate::weight_loader::{LoadError, WeightContainer};

// ============================================================================
// Dtype
// ============================================================================

/// Supported safetensors dtypes for weight loading
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I8,
    I32,
    I64,
    U8,
    U32,
    Bool,
}

impl Dtype {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(Dtype::F32),
            "F16" => Some(Dtype::F16),
            "BF16" => Some(Dtype::BF16),
            "I8" => Some(Dtype::I8),
            "I32" => Some(Dtype::I32),
            "I64" => Some(Dtype::I64),
            "U8" => Some(Dtype::U8),
            "U32" => Some(Dtype::U32),
            "BOOL" => Some(Dtype::Bool),
            _ => None,
        }
    }

    fn bytes_per_element(self) -> usize {
        match self {
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
            Dtype::I64 => 8,
        }
    }
}

// ============================================================================
// Tensor Metadata
// ============================================================================

/// Metadata for a single tensor in the safetensors header
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte offsets [start, end] within the data region
    pub data_offsets: [u64; 2],
}

impl TensorInfo {
    fn byte_len(&self) -> u64 {
        self.data_offsets[1] - self.data_offsets[0]
    }

    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

// ============================================================================
// Header Parsing
// ============================================================================

/// Parse the JSON safetensors header into a map of tensor name → TensorInfo.
/// The `__metadata__` key is silently skipped.
fn parse_header(json: &str) -> Result<HashMap<String, TensorInfo>, LoadError> {
    let root: Value = serde_json::from_str(json)
        .map_err(|e| LoadError::ParseError(format!("safetensors header JSON: {}", e)))?;

    let obj = root.as_object().ok_or_else(|| {
        LoadError::ParseError("safetensors header is not a JSON object".to_string())
    })?;

    let mut tensors = HashMap::new();

    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }

        let dtype_str = meta["dtype"]
            .as_str()
            .ok_or_else(|| LoadError::ParseError(format!("missing dtype for {}", name)))?;

        let dtype = Dtype::from_str(dtype_str).ok_or_else(|| {
            LoadError::UnsupportedFormat(format!("dtype {} in tensor {}", dtype_str, name))
        })?;

        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or_else(|| LoadError::ParseError(format!("missing shape for {}", name)))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| {
                        LoadError::ParseError(format!("non-integer shape dim in {}", name))
                    })
                    .map(|x| x as usize)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let offsets = meta["data_offsets"]
            .as_array()
            .ok_or_else(|| LoadError::ParseError(format!("missing data_offsets for {}", name)))?;

        if offsets.len() != 2 {
            return Err(LoadError::ParseError(format!(
                "data_offsets for {} must have 2 elements",
                name
            )));
        }

        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| LoadError::ParseError(format!("invalid offset[0] for {}", name)))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| LoadError::ParseError(format!("invalid offset[1] for {}", name)))?;

        tensors.insert(
            name.clone(),
            TensorInfo {
                dtype,
                shape,
                data_offsets: [start, end],
            },
        );
    }

    Ok(tensors)
}

// ============================================================================
// Dtype Conversion
// ============================================================================

/// Convert BF16 bytes (little-endian) to f32.
///
/// BF16 is identical to the upper 16 bits of F32 (same exponent, truncated mantissa).
/// Conversion: prepend two zero bytes in little-endian → [0, 0, bf16_lo, bf16_hi].
#[inline]
fn bf16_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(bytes[0]) | (u32::from(bytes[1]) << 8);
    f32::from_bits(bits << 16)
}

/// Convert F16 (IEEE 754 half-precision, little-endian) to f32.
#[inline]
fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes) as u32;
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;

    let f32_bits: u32 = if exp == 0 {
        if mantissa == 0 {
            // +/- zero
            sign << 31
        } else {
            // Subnormal f16 → normalized f32
            let mut m = mantissa;
            let mut e = 0u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e += 1;
            }
            let f32_exp = 127 - 15 - e + 1;
            (sign << 31) | (f32_exp << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN
        (sign << 31) | (0xff << 23) | (mantissa << 13)
    } else {
        // Normal
        (sign << 31) | ((exp + 127 - 15) << 23) | (mantissa << 13)
    };

    f32::from_bits(f32_bits)
}

/// Convert raw bytes to a Vec<f32> according to dtype.
fn bytes_to_f32_vec(bytes: &[u8], dtype: Dtype, n: usize) -> Result<Vec<f32>, LoadError> {
    let bpe = dtype.bytes_per_element();
    let expected_bytes = n * bpe;
    if bytes.len() < expected_bytes {
        return Err(LoadError::ParseError(format!(
            "expected {} bytes for {} elements of {:?}, got {}",
            expected_bytes,
            n,
            dtype,
            bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(n);

    match dtype {
        Dtype::F32 => {
            for chunk in bytes[..expected_bytes].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Dtype::BF16 => {
            for chunk in bytes[..expected_bytes].chunks_exact(2) {
                out.push(bf16_to_f32([chunk[0], chunk[1]]));
            }
        }
        Dtype::F16 => {
            for chunk in bytes[..expected_bytes].chunks_exact(2) {
                out.push(f16_to_f32([chunk[0], chunk[1]]));
            }
        }
        Dtype::I8 => {
            for &b in &bytes[..expected_bytes] {
                out.push(b as i8 as f32);
            }
        }
        Dtype::U8 => {
            for &b in &bytes[..expected_bytes] {
                out.push(b as f32);
            }
        }
        Dtype::I32 => {
            for chunk in bytes[..expected_bytes].chunks_exact(4) {
                let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(v as f32);
            }
        }
        Dtype::U32 => {
            for chunk in bytes[..expected_bytes].chunks_exact(4) {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(v as f32);
            }
        }
        Dtype::I64 => {
            for chunk in bytes[..expected_bytes].chunks_exact(8) {
                let v = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(v as f32);
            }
        }
        Dtype::Bool => {
            for &b in &bytes[..expected_bytes] {
                out.push(if b != 0 { 1.0 } else { 0.0 });
            }
        }
    }

    Ok(out)
}

// ============================================================================
// File Reader
// ============================================================================

/// Public re-export for crate-internal use by `Gemma4Loader`.
///
/// Reads raw bytes for a tensor given an already-open file handle, the
/// `TensorInfo` from the header, and the data-region start offset.
/// Parse a safetensors header and return the tensor table plus the byte
/// offset where the data region starts (for use with `read_tensor_bytes_pub`).
pub fn read_header_pub(path: &Path) -> Result<(HashMap<String, TensorInfo>, u64), LoadError> {
    read_header(path)
}

pub fn read_tensor_bytes_pub(
    file: &mut fs::File,
    info: &TensorInfo,
    data_start: u64,
) -> Result<Vec<u8>, LoadError> {
    read_tensor_bytes(file, info, data_start)
}

/// Public re-export of dtype→f32 conversion for crate-internal use.
pub fn bytes_to_f32_vec_pub(bytes: &[u8], dtype: Dtype, n: usize) -> Result<Vec<f32>, LoadError> {
    bytes_to_f32_vec(bytes, dtype, n)
}

/// Unpack 2-bit ternary values from U8-packed bytes (BitNet B1.58 format).
///
/// BitNet packs 4 ternary values per byte using **LSB-first** ordering:
///   bits [1:0] → logical row `4*i + 0`
///   bits [3:2] → logical row `4*i + 1`
///   bits [5:4] → logical row `4*i + 2`
///   bits [7:6] → logical row `4*i + 3`
///
/// Encoding (stored as `w + 1` to avoid negative bytes):
///   `0b00` (0) → **−1** × scale
///   `0b01` (1) → **0**
///   `0b10` (2) → **+1** × scale
///   `0b11`     → never used
///
/// The typical weight distribution is ~25% −1, ~50% 0, ~25% +1.
///
/// # Arguments
/// * `bytes`         - Raw packed bytes laid out row-major as `[n_packed_rows, n_cols]`
/// * `n_packed_rows` - Number of packed rows in the stored tensor (= logical_rows / 4)
/// * `n_cols`        - Number of columns (input features), unchanged by packing
/// * `scale`         - Per-tensor dequantization scale
///
/// # Returns
/// Dequantized weight matrix of shape `[n_packed_rows * 4, n_cols]`
/// Unpack U8-packed ternary weights into f32, applying the per-tensor weight scale.
///
/// # Packing format
/// HuggingFace stride-of-`n_packed_rows` layout (matches `pack_weights` /
/// `unpack_weights` in `transformers/integrations/bitnet.py`):
///
/// Bit-pair `k` of packed row `i` holds logical row `i + k * n_packed_rows`.
/// - `k=0` (bits\[1:0\]): logical rows 0 .. n_packed_rows-1
/// - `k=1` (bits\[3:2\]): logical rows n_packed_rows .. 2*n_packed_rows-1
/// - `k=2` (bits\[5:4\]): logical rows 2*n_packed_rows .. 3*n_packed_rows-1
/// - `k=3` (bits\[7:6\]): logical rows 3*n_packed_rows .. 4*n_packed_rows-1
///
/// Encoding: stored = w + 1, so `0b00` → w = −1, `0b01` → w = 0, `0b10` → w = +1.
///
/// # Scale convention (matches `AutoBitLinear.forward` in transformers)
/// `AutoBitLinear` computes: `ActQuant(x) @ w_unscaled.T * weight_scale`.
/// Baking `weight_scale` into the stored weights gives equivalent results:
/// `act_quant(x) @ (w_unscaled * weight_scale).T`.
/// Therefore non-zero entries are stored as `±weight_scale`.
pub fn unpack_u8_ternary(
    bytes: &[u8],
    n_packed_rows: usize,
    n_cols: usize,
    scale: f32,
) -> Array2<f32> {
    let n_logical_rows = n_packed_rows * 4;
    let mut out = Array2::<f32>::zeros((n_logical_rows, n_cols));

    for i in 0..n_packed_rows {
        for j in 0..n_cols {
            let byte = bytes[i * n_cols + j];
            for k in 0..4usize {
                // Bit-pair k of packed row i → logical row i + k * n_packed_rows
                let bits = (byte >> (k * 2)) & 0b11;
                // Encoding: stored = w + 1  →  w = stored - 1
                // Effective weight = w * scale  (AutoBitLinear multiplies by weight_scale)
                let val = match bits {
                    0b00 => -scale, // w = -1 → -scale
                    0b01 => 0.0f32, // w =  0
                    0b10 => scale,  // w = +1 → +scale
                    _ => 0.0f32,    // 0b11 never present
                };
                out[[i + k * n_packed_rows, j]] = val;
            }
        }
    }

    out
}

/// Read the header and return (header_map, data_region_start_offset).
///
/// `data_region_start_offset` is the file offset at which tensor data begins
/// (= 8 + header_len). Tensor `data_offsets` are relative to this.
fn read_header(path: &Path) -> Result<(HashMap<String, TensorInfo>, u64), LoadError> {
    let mut file = fs::File::open(path)?;

    // Read 8-byte header length
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| LoadError::ParseError(format!("could not read header length: {}", e)))?;
    let header_len = u64::from_le_bytes(len_buf);

    if header_len > 100 * 1024 * 1024 {
        return Err(LoadError::ParseError(format!(
            "safetensors header suspiciously large: {} bytes",
            header_len
        )));
    }

    // Read JSON header
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)
        .map_err(|e| LoadError::ParseError(format!("could not read header: {}", e)))?;

    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| LoadError::ParseError(format!("header not valid UTF-8: {}", e)))?;

    let tensors = parse_header(header_str)?;
    let data_start = 8 + header_len;

    Ok((tensors, data_start))
}

/// Read a single tensor's raw bytes from an open file.
fn read_tensor_bytes(
    file: &mut fs::File,
    info: &TensorInfo,
    data_start: u64,
) -> Result<Vec<u8>, LoadError> {
    let byte_len = info.byte_len() as usize;
    let offset = data_start + info.data_offsets[0];

    file.seek(SeekFrom::Start(offset))?;

    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)
        .map_err(|e| LoadError::ParseError(format!("read_tensor_bytes: {}", e)))?;

    Ok(buf)
}

// ============================================================================
// Public API
// ============================================================================

/// Loader for the SafeTensors format
pub struct SafetensorsLoader;

impl SafetensorsLoader {
    /// Load all tensors from a single `.safetensors` file into a `WeightContainer`.
    ///
    /// Tensors are converted to f32 regardless of on-disk dtype (BF16, F16, etc.).
    /// 1-D tensors go into `weights_1d`; 2-D tensors go into `weights`.
    /// Higher-rank tensors are skipped (logged to stderr in debug builds).
    pub fn load_file(path: &Path) -> Result<WeightContainer, LoadError> {
        let (header, data_start) = read_header(path)?;
        let mut file = fs::File::open(path)?;
        let mut container = WeightContainer::new();

        for (name, info) in &header {
            Self::load_tensor_into(&mut file, name, info, data_start, &mut container)?;
        }

        Ok(container)
    }

    /// Inspect a `.safetensors` file and return tensor metadata without loading data.
    ///
    /// Useful for validating a file or planning streaming loads.
    pub fn inspect(path: &Path) -> Result<HashMap<String, TensorInfo>, LoadError> {
        let (header, _) = read_header(path)?;
        Ok(header)
    }

    /// Load a directory of safetensors weights.
    ///
    /// Handles two cases:
    /// 1. **Sharded**: directory contains `model.safetensors.index.json` → load each
    ///    referenced shard exactly once, in the order they appear in the index.
    /// 2. **Single file**: directory contains a single `model.safetensors` or the first
    ///    `*.safetensors` file found.
    ///
    /// All tensors are merged into one `WeightContainer`.
    pub fn load_dir(dir: &Path) -> Result<WeightContainer, LoadError> {
        // Check for sharded index first
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            return Self::load_sharded(dir, &index_path);
        }

        // Try canonical single-file name
        let single = dir.join("model.safetensors");
        if single.exists() {
            return Self::load_file(&single);
        }

        // Fall back: first *.safetensors in the directory
        let entries = fs::read_dir(dir)?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                return Self::load_file(&p);
            }
        }

        Err(LoadError::UnsupportedFormat(format!(
            "no safetensors files found in {}",
            dir.display()
        )))
    }

    /// List shards referenced by the index without loading them.
    ///
    /// Returns unique shard paths in the order they first appear in the weight map.
    pub fn list_shards(dir: &Path) -> Result<Vec<PathBuf>, LoadError> {
        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.exists() {
            return Err(LoadError::UnsupportedFormat(format!(
                "no model.safetensors.index.json in {}",
                dir.display()
            )));
        }
        let (_, shard_map) = Self::parse_index(&index_path)?;
        let mut seen = std::collections::HashSet::new();
        let mut shards = Vec::new();
        for shard_name in shard_map.values() {
            if seen.insert(shard_name.clone()) {
                shards.push(dir.join(shard_name));
            }
        }
        Ok(shards)
    }

    /// Load a single named tensor from a `.safetensors` file.
    ///
    /// Returns `None` if the tensor is not present in the file.
    /// Returns a 1-D array for 1-D tensors, error otherwise (use `load_tensor_2d` for 2-D).
    pub fn load_tensor_1d(
        path: &Path,
        tensor_name: &str,
    ) -> Result<Option<Array1<f32>>, LoadError> {
        let (header, data_start) = read_header(path)?;
        let info = match header.get(tensor_name) {
            None => return Ok(None),
            Some(i) => i,
        };

        if info.shape.len() != 1 {
            return Err(LoadError::ShapeMismatch {
                name: tensor_name.to_string(),
                expected: vec![0],
                found: info.shape.clone(),
            });
        }

        let mut file = fs::File::open(path)?;
        let bytes = read_tensor_bytes(&mut file, info, data_start)?;
        let floats = bytes_to_f32_vec(&bytes, info.dtype, info.n_elements())?;
        Ok(Some(Array1::from_vec(floats)))
    }

    /// Load a single named 2-D tensor from a `.safetensors` file.
    ///
    /// Returns `None` if the tensor is not present in the file.
    pub fn load_tensor_2d(
        path: &Path,
        tensor_name: &str,
    ) -> Result<Option<Array2<f32>>, LoadError> {
        let (header, data_start) = read_header(path)?;
        let info = match header.get(tensor_name) {
            None => return Ok(None),
            Some(i) => i,
        };

        if info.shape.len() != 2 {
            return Err(LoadError::ShapeMismatch {
                name: tensor_name.to_string(),
                expected: vec![0, 0],
                found: info.shape.clone(),
            });
        }

        let mut file = fs::File::open(path)?;
        let bytes = read_tensor_bytes(&mut file, info, data_start)?;
        let floats = bytes_to_f32_vec(&bytes, info.dtype, info.n_elements())?;
        let arr = Array2::from_shape_vec((info.shape[0], info.shape[1]), floats).map_err(|e| {
            LoadError::ParseError(format!("reshape failed for {}: {}", tensor_name, e))
        })?;
        Ok(Some(arr))
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    fn load_tensor_into(
        file: &mut fs::File,
        name: &str,
        info: &TensorInfo,
        data_start: u64,
        container: &mut WeightContainer,
    ) -> Result<(), LoadError> {
        match info.shape.len() {
            0 => {
                // Scalar — skip
            }
            1 => {
                let bytes = read_tensor_bytes(file, info, data_start)?;
                let floats = bytes_to_f32_vec(&bytes, info.dtype, info.n_elements())?;
                container.add_weight_1d(name, Array1::from_vec(floats));
            }
            2 => {
                let bytes = read_tensor_bytes(file, info, data_start)?;
                let floats = bytes_to_f32_vec(&bytes, info.dtype, info.n_elements())?;
                let arr = Array2::from_shape_vec((info.shape[0], info.shape[1]), floats).map_err(
                    |e| LoadError::ParseError(format!("reshape 2D {} failed: {}", name, e)),
                )?;
                container.add_weight(name, arr);
            }
            _ => {
                // Higher-rank tensors (e.g. conv kernels, MoE stacked weights)
                // Flatten to 2D: [shape[0], rest]
                let rows = info.shape[0];
                let cols: usize = info.shape[1..].iter().product();
                let bytes = read_tensor_bytes(file, info, data_start)?;
                let floats = bytes_to_f32_vec(&bytes, info.dtype, info.n_elements())?;
                let arr = Array2::from_shape_vec((rows, cols), floats).map_err(|e| {
                    LoadError::ParseError(format!(
                        "reshape {}D {} failed: {}",
                        info.shape.len(),
                        name,
                        e
                    ))
                })?;
                container.add_weight(name, arr);
            }
        }
        Ok(())
    }

    /// Parse `model.safetensors.index.json` → (metadata, weight_map).
    ///
    /// `weight_map` maps tensor_name → shard_filename.
    fn parse_index(index_path: &Path) -> Result<(Value, HashMap<String, String>), LoadError> {
        let raw = fs::read_to_string(index_path)?;
        let root: Value = serde_json::from_str(&raw)
            .map_err(|e| LoadError::ParseError(format!("index JSON parse: {}", e)))?;

        let weight_map = root["weight_map"]
            .as_object()
            .ok_or_else(|| LoadError::ParseError("index missing weight_map".to_string()))?
            .iter()
            .map(|(k, v)| {
                v.as_str()
                    .map(|s| (k.clone(), s.to_string()))
                    .ok_or_else(|| LoadError::ParseError(format!("non-string shard for {}", k)))
            })
            .collect::<Result<HashMap<_, _>, _>>()?;

        let metadata = root["metadata"].clone();
        Ok((metadata, weight_map))
    }

    fn load_sharded(dir: &Path, index_path: &Path) -> Result<WeightContainer, LoadError> {
        let (_, weight_map) = Self::parse_index(index_path)?;

        // Collect unique shards in stable order (sort for determinism)
        let mut shard_names: Vec<String> = {
            let mut s: Vec<String> = weight_map.values().cloned().collect();
            s.sort();
            s.dedup();
            s
        };
        shard_names.sort();

        let mut container = WeightContainer::new();
        for shard_name in &shard_names {
            let shard_path = dir.join(shard_name);
            if !shard_path.exists() {
                return Err(LoadError::Io(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("shard not found: {}", shard_path.display()),
                )));
            }
            let (header, data_start) = read_header(&shard_path)?;
            let mut file = fs::File::open(&shard_path)?;
            for (name, info) in &header {
                Self::load_tensor_into(&mut file, name, info, data_start, &mut container)?;
            }
        }

        Ok(container)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Build a minimal valid safetensors file in memory.
    ///
    /// Creates a file with two tensors:
    /// - "weight": F32 [2, 3]
    /// - "bias":   F32 [3]
    fn make_safetensors_bytes(tensors: &[(&str, Dtype, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        // Build data region first to compute offsets
        let mut data: Vec<u8> = Vec::new();
        let mut offsets: Vec<(u64, u64)> = Vec::new();

        for (_, dtype, _, values) in tensors {
            let start = data.len() as u64;
            match dtype {
                Dtype::F32 => {
                    for &v in values {
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                }
                Dtype::BF16 => {
                    for &v in values {
                        let bits = v.to_bits();
                        let bf16 = (bits >> 16) as u16;
                        data.extend_from_slice(&bf16.to_le_bytes());
                    }
                }
                _ => unimplemented!("test dtype"),
            }
            let end = data.len() as u64;
            offsets.push((start, end));
        }

        // Build JSON header
        let mut entries: Vec<String> = Vec::new();
        for (i, (name, dtype, shape, _)) in tensors.iter().enumerate() {
            let dtype_str = match dtype {
                Dtype::F32 => "F32",
                Dtype::BF16 => "BF16",
                _ => unimplemented!(),
            };
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let (s, e) = offsets[i];
            entries.push(format!(
                r#""{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}}"#,
                name, dtype_str, shape_str, s, e
            ));
        }
        let json = format!("{{{}}}", entries.join(","));
        let json_bytes = json.as_bytes();

        // Assemble: 8-byte header len + header + data
        let mut out: Vec<u8> = Vec::new();
        let header_len = json_bytes.len() as u64;
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(json_bytes);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn test_bf16_to_f32_known_values() {
        // 1.0f32 = 0x3F80_0000 → BF16 = 0x3F80 → bytes [0x80, 0x3F]
        let one = bf16_to_f32([0x80, 0x3F]);
        assert!((one - 1.0f32).abs() < 1e-6, "expected 1.0, got {}", one);

        // 0.0
        let zero = bf16_to_f32([0x00, 0x00]);
        assert_eq!(zero, 0.0f32);

        // -2.0f32 = 0xC000_0000 → BF16 = 0xC000 → bytes [0x00, 0xC0]
        let neg_two = bf16_to_f32([0x00, 0xC0]);
        assert!(
            (neg_two - (-2.0f32)).abs() < 1e-6,
            "expected -2.0, got {}",
            neg_two
        );
    }

    #[test]
    fn test_f16_to_f32_known_values() {
        // 1.0 in F16 = 0x3C00 → [0x00, 0x3C]
        let one = f16_to_f32([0x00, 0x3C]);
        assert!((one - 1.0f32).abs() < 1e-4, "expected 1.0, got {}", one);

        // 0.0
        let zero = f16_to_f32([0x00, 0x00]);
        assert_eq!(zero, 0.0f32);

        // -1.0 in F16 = 0xBC00 → [0x00, 0xBC]
        let neg_one = f16_to_f32([0x00, 0xBC]);
        assert!(
            (neg_one - (-1.0f32)).abs() < 1e-4,
            "expected -1.0, got {}",
            neg_one
        );

        // Infinity: 0x7C00 → [0x00, 0x7C]
        let inf = f16_to_f32([0x00, 0x7C]);
        assert!(inf.is_infinite() && inf > 0.0);
    }

    #[test]
    fn test_parse_header_basic() {
        let json = r#"{
            "__metadata__": {"format":"pt"},
            "weight": {"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
            "bias":   {"dtype":"BF16","shape":[3],  "data_offsets":[24,30]}
        }"#;

        let h = parse_header(json).unwrap();
        assert_eq!(h.len(), 2);

        let w = &h["weight"];
        assert_eq!(w.dtype, Dtype::F32);
        assert_eq!(w.shape, vec![2, 3]);
        assert_eq!(w.data_offsets, [0, 24]);

        let b = &h["bias"];
        assert_eq!(b.dtype, Dtype::BF16);
        assert_eq!(b.shape, vec![3]);
        assert_eq!(b.data_offsets, [24, 30]);
    }

    #[test]
    fn test_load_file_f32() {
        let values_2d = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let values_1d = vec![0.5f32, 1.5, 2.5];

        let bytes = make_safetensors_bytes(&[
            ("weight", Dtype::F32, vec![2, 3], values_2d.clone()),
            ("bias", Dtype::F32, vec![3], values_1d.clone()),
        ]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let container = SafetensorsLoader::load_file(tmp.path()).unwrap();
        assert_eq!(container.len(), 2);

        let w = container.get_weight("weight").unwrap();
        assert_eq!(w.shape(), &[2, 3]);
        for (i, &v) in values_2d.iter().enumerate() {
            assert!((w.as_slice().unwrap()[i] - v).abs() < 1e-6);
        }

        let b = container.get_weight_1d("bias").unwrap();
        assert_eq!(b.len(), 3);
        for (i, &v) in values_1d.iter().enumerate() {
            assert!((b[i] - v).abs() < 1e-6);
        }
    }

    #[test]
    fn test_load_file_bf16() {
        let values = vec![1.0f32, -1.0, 2.0, 0.5, -0.5, 0.0];
        let bytes = make_safetensors_bytes(&[("w", Dtype::BF16, vec![2, 3], values.clone())]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let container = SafetensorsLoader::load_file(tmp.path()).unwrap();
        let w = container.get_weight("w").unwrap();

        for (i, &expected) in values.iter().enumerate() {
            let got = w.as_slice().unwrap()[i];
            assert!(
                (got - expected).abs() < 1e-2,
                "element {}: expected {}, got {}",
                i,
                expected,
                got
            );
        }
    }

    #[test]
    fn test_inspect() {
        let bytes = make_safetensors_bytes(&[("a", Dtype::F32, vec![4, 8], vec![0.0; 32])]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let info = SafetensorsLoader::inspect(tmp.path()).unwrap();
        assert_eq!(info.len(), 1);
        let a = &info["a"];
        assert_eq!(a.shape, vec![4, 8]);
        assert_eq!(a.dtype, Dtype::F32);
    }

    #[test]
    fn test_load_tensor_2d() {
        let values = vec![1.0f32, 2.0, 3.0, 4.0];
        let bytes = make_safetensors_bytes(&[
            ("mat", Dtype::F32, vec![2, 2], values.clone()),
            ("vec", Dtype::F32, vec![2], vec![5.0, 6.0]),
        ]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let mat = SafetensorsLoader::load_tensor_2d(tmp.path(), "mat")
            .unwrap()
            .unwrap();
        assert_eq!(mat.shape(), &[2, 2]);
        assert_eq!(mat[[0, 0]], 1.0);
        assert_eq!(mat[[1, 1]], 4.0);

        // tensor not present
        let missing = SafetensorsLoader::load_tensor_2d(tmp.path(), "nonexistent").unwrap();
        assert!(missing.is_none());
    }

    #[test]
    fn test_load_tensor_1d() {
        let bytes =
            make_safetensors_bytes(&[("norm", Dtype::F32, vec![4], vec![1.0, 2.0, 3.0, 4.0])]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let v = SafetensorsLoader::load_tensor_1d(tmp.path(), "norm")
            .unwrap()
            .unwrap();
        assert_eq!(v.len(), 4);
        assert_eq!(v[2], 3.0);
    }

    #[test]
    fn test_load_sharded() {
        use std::fs;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();

        // Shard 1: embedding
        let shard1_bytes = make_safetensors_bytes(&[(
            "model.embed_tokens.weight",
            Dtype::F32,
            vec![10, 8],
            vec![0.1f32; 80],
        )]);
        fs::write(dir.path().join("shard-1-of-2.safetensors"), &shard1_bytes).unwrap();

        // Shard 2: a projection
        let shard2_bytes = make_safetensors_bytes(&[(
            "model.layers.0.self_attn.q_proj.weight",
            Dtype::F32,
            vec![8, 8],
            vec![0.2f32; 64],
        )]);
        fs::write(dir.path().join("shard-2-of-2.safetensors"), &shard2_bytes).unwrap();

        // Index file
        let index = serde_json::json!({
            "metadata": {"total_size": 144 * 4},
            "weight_map": {
                "model.embed_tokens.weight": "shard-1-of-2.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "shard-2-of-2.safetensors"
            }
        });
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();

        let container = SafetensorsLoader::load_dir(dir.path()).unwrap();
        assert_eq!(container.len(), 2);
        assert!(container.has_weight("model.embed_tokens.weight"));
        assert!(container.has_weight("model.layers.0.self_attn.q_proj.weight"));
    }

    #[test]
    fn test_list_shards() {
        use std::fs;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let index = serde_json::json!({
            "metadata": {},
            "weight_map": {
                "a": "shard-1-of-2.safetensors",
                "b": "shard-1-of-2.safetensors",
                "c": "shard-2-of-2.safetensors"
            }
        });
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();

        let shards = SafetensorsLoader::list_shards(dir.path()).unwrap();
        assert_eq!(shards.len(), 2);
    }

    #[test]
    fn test_higher_rank_flattened() {
        // 3D tensor [2, 3, 4] should be stored as 2D [2, 12]
        let bytes =
            make_safetensors_bytes(&[("tensor3d", Dtype::F32, vec![2, 3, 4], vec![1.0f32; 24])]);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();

        let container = SafetensorsLoader::load_file(tmp.path()).unwrap();
        let w = container.get_weight("tensor3d").unwrap();
        assert_eq!(w.shape(), &[2, 12]);
    }
}
