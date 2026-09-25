//! Bonsai 27B (Qwen3.6-27B hybrid) text model consuming MLX-packed binary /
//! ternary weights directly.
//!
//! Reference: HF `modeling_qwen3_5.py` and mlx-lm `qwen3_5.py`. Conventions
//! that matter:
//! - MLX packs store RMSNorm weights already offset by +1 (HF uses `1 + w`),
//!   so every norm here is plain `x_norm * w`.
//! - Attention `q_proj` emits `[query | gate]` per head (`2 * head_dim`);
//!   output is multiplied by `sigmoid(gate)` before `o_proj`.
//! - RoPE rotates only the first `head_dim * partial_rotary_factor` dims
//!   (rotate-half pairing); text-only mRoPE collapses to plain RoPE.
//! - Gated DeltaNet: depthwise causal conv (k=4) + SiLU, l2-normed q/k with
//!   q scaled by `1/sqrt(dk)`, `beta = sigmoid(b)`,
//!   `decay = exp(-exp(A_log) * softplus(a + dt_bias))`, recurrent state
//!   `S[h] ∈ R^{dk×dv}` per value head, then gated RMSNorm and `out_proj`.
//!
//! Weights stay packed: one sign bit-plane (+ one non-zero plane for ternary)
//! plus a per-group f32 scale. Matmuls use NEON on arm64 and Rayon over rows.

use std::fs;
use std::path::Path;

pub mod attention_ctl;
#[cfg(target_os = "macos")]
pub mod metal_decode;
#[cfg(target_os = "macos")]
pub mod metal_gemv;
pub mod pool;
pub mod repeat_probe;

use ndarray::Array2;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Process-wide: quantise activations to int8 (per 128-group absmax) inside
/// `QuantLinear::matmul` and use the `vdotq_s32` kernel. Off = exact f32 path.
static INT8_ACTIVATIONS: AtomicBool = AtomicBool::new(false);

pub fn set_int8_activations(on: bool) {
    INT8_ACTIVATIONS.store(on, Ordering::Relaxed);
}

/// Rows per pool chunk in `rows_par` (`BONSAI_MIN_ROWS`, default 128). Larger chunks give
/// the hardware prefetcher longer contiguous streams; smaller ones balance P/E cores better.
/// `bonsai_gemv_bench --stream`: 64 → 214 GB/s, 128 → 231, 256 → 211 on the M5 Pro.
fn min_rows_per_job() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("BONSAI_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(128)
    })
}

pub fn int8_activations() -> bool {
    INT8_ACTIVATIONS.load(Ordering::Relaxed)
}

/// Calling-thread wall times; matmul includes the separately reported activation preparation.
#[derive(Debug, Clone)]
pub struct ProfileEntry {
    pub name: &'static str,
    pub calls: u64,
    pub seconds: f64,
}

thread_local! {
    static PROFILE: std::cell::RefCell<Option<std::collections::BTreeMap<&'static str, (u64, f64)>>> = const { std::cell::RefCell::new(None) };
}

/// Reset and enable aggregate timers on this thread; Rayon workers are timed by their caller.
pub fn start_profile() {
    PROFILE.with(|p| *p.borrow_mut() = Some(Default::default()));
}

/// Disable timers and return totals since `start_profile`.
pub fn finish_profile() -> Vec<ProfileEntry> {
    PROFILE.with(|p| {
        p.borrow_mut()
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|(name, (calls, seconds))| ProfileEntry {
                name,
                calls,
                seconds,
            })
            .collect()
    })
}

struct ProfileTimer(Option<(&'static str, std::time::Instant)>);

impl ProfileTimer {
    fn new(name: &'static str) -> Self {
        Self(
            PROFILE
                .with(|p| p.borrow().is_some())
                .then(|| (name, std::time::Instant::now())),
        )
    }
}

impl Drop for ProfileTimer {
    fn drop(&mut self) {
        if let Some((name, start)) = self.0 {
            let elapsed = start.elapsed().as_secs_f64();
            PROFILE.with(|p| {
                if let Some(p) = p.borrow_mut().as_mut() {
                    let entry = p.entry(name).or_default();
                    entry.0 += 1;
                    entry.1 += elapsed;
                }
            });
        }
    }
}

use crate::mlx_quant::{MlxQuantConfig, MlxQuantTensor};
use crate::safetensors::{
    bytes_to_f32_vec_pub, read_header_pub, read_tensor_bytes_pub, Dtype, TensorInfo,
};
use crate::weight_loader::LoadError;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BonsaiConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// `true` = Gated DeltaNet ("linear_attention"), `false` = full attention.
    pub layer_is_linear: Vec<bool>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub vocab_size: usize,
    pub quant: MlxQuantConfig,
    /// Bonsai 2: Hadamard block per packed module (full tensor name → block), from the
    /// top-level `modules` list. Empty for unrotated packs.
    pub hadamard_blocks: std::collections::HashMap<String, usize>,
}

impl BonsaiConfig {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let tc = v.get("text_config").ok_or("missing text_config")?;
        let num = |k: &str| -> Result<f64, String> {
            tc.get(k)
                .and_then(|x| x.as_f64())
                .ok_or_else(|| format!("text_config.{k} missing"))
        };
        let layer_types = tc
            .get("layer_types")
            .and_then(|x| x.as_array())
            .ok_or("text_config.layer_types missing")?;
        let layer_is_linear = layer_types
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => Err(format!("unknown layer type {other:?}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rope = tc.get("rope_parameters");
        let rope_theta = rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| tc.get("rope_theta").and_then(|x| x.as_f64()))
            .ok_or("rope_theta missing")? as f32;
        let partial_rotary_factor = rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|x| x.as_f64())
            .or_else(|| tc.get("partial_rotary_factor").and_then(|x| x.as_f64()))
            .unwrap_or(1.0) as f32;
        let cfg = Self {
            hidden_size: num("hidden_size")? as usize,
            num_hidden_layers: num("num_hidden_layers")? as usize,
            layer_is_linear,
            num_attention_heads: num("num_attention_heads")? as usize,
            num_key_value_heads: num("num_key_value_heads")? as usize,
            head_dim: num("head_dim")? as usize,
            intermediate_size: num("intermediate_size")? as usize,
            rms_norm_eps: num("rms_norm_eps")? as f32,
            rope_theta,
            partial_rotary_factor,
            linear_num_key_heads: num("linear_num_key_heads")? as usize,
            linear_num_value_heads: num("linear_num_value_heads")? as usize,
            linear_key_head_dim: num("linear_key_head_dim")? as usize,
            linear_value_head_dim: num("linear_value_head_dim")? as usize,
            linear_conv_kernel_dim: num("linear_conv_kernel_dim")? as usize,
            vocab_size: num("vocab_size")? as usize,
            quant: MlxQuantConfig::from_config_json(json)?,
            hadamard_blocks: v
                .get("modules")
                .and_then(|m| m.as_array())
                .map(|mods| {
                    mods.iter()
                        .filter_map(|m| {
                            let path = m.get("path")?.as_str()?;
                            let block = m.get("block")?.as_u64()? as usize;
                            (block > 0).then(|| (format!("language_model.{path}"), block))
                        })
                        .collect()
                })
                .unwrap_or_default(),
        };
        if cfg.layer_is_linear.len() != cfg.num_hidden_layers {
            return Err("layer_types length != num_hidden_layers".into());
        }
        Ok(cfg)
    }

    pub fn key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.partial_rotary_factor) as usize
    }
}

// ---------------------------------------------------------------------------
// Packed linear
// ---------------------------------------------------------------------------

/// Weight matrix `[rows, cols]` with values `s[r, c/group] * t[r, c]`, `t ∈ {-1, 0, +1}`,
/// stored as packed codes in the MLX word order. Ternary: 2 bits/weight, weight `i` at
/// bits `2(i%4)` of byte `i/4`, code 0 = -1, 1 = 0, 2 = +1. Binary: 1 bit/weight at bit
/// `i%8` of byte `i/8`, 1 = +1. Kernels expand 16-byte blocks (64 ternary / 128 binary
/// weights) with nibble table lookups (int8) or scalar bit compaction (f32).
pub struct QuantLinear {
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    ternary: bool,
    bytes_per_row: usize,
    codes: Vec<u8>,
    /// `[rows * groups]`
    scales: Vec<f32>,
    hadamard: Option<Hadamard>,
}

/// Blockwise Hadamard rotation folded into the stored weights (Bonsai 2). The runtime
/// feeds `H · (signs ⊙ x)` per block, `H` the Sylvester Walsh–Hadamard matrix scaled by
/// `1/√block`; a rotated embedding row takes the inverse, `signs ⊙ H · w`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hadamard {
    pub block: usize,
    /// ±1 per input column.
    pub signs: Vec<f32>,
}

impl Hadamard {
    /// In-place Sylvester WHT of one power-of-two block, times `scale`.
    fn wht(v: &mut [f32], scale: f32) {
        let n = v.len();
        let mut h = 1;
        if n >= 8 {
            // Stages h = 1, 2, 4 as one unrolled 8-point pass (the per-stage loop overhead
            // dominates at these widths).
            for c in v.chunks_exact_mut(8) {
                let a: [f32; 8] = c.try_into().unwrap();
                let s0 = [
                    a[0] + a[1],
                    a[0] - a[1],
                    a[2] + a[3],
                    a[2] - a[3],
                    a[4] + a[5],
                    a[4] - a[5],
                    a[6] + a[7],
                    a[6] - a[7],
                ];
                let s1 = [
                    s0[0] + s0[2],
                    s0[1] + s0[3],
                    s0[0] - s0[2],
                    s0[1] - s0[3],
                    s0[4] + s0[6],
                    s0[5] + s0[7],
                    s0[4] - s0[6],
                    s0[5] - s0[7],
                ];
                for i in 0..4 {
                    c[i] = s1[i] + s1[i + 4];
                    c[i + 4] = s1[i] - s1[i + 4];
                }
            }
            h = 8;
        }
        while h < n {
            let last = 2 * h == n;
            for pair in v.chunks_exact_mut(2 * h) {
                // Split halves so the butterfly is a plain zip and auto-vectorises.
                let (lo, hi) = pair.split_at_mut(h);
                if last {
                    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                        let (x, y) = (*a, *b);
                        *a = (x + y) * scale;
                        *b = (x - y) * scale;
                    }
                } else {
                    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                        let (x, y) = (*a, *b);
                        *a = x + y;
                        *b = x - y;
                    }
                }
            }
            h *= 2;
        }
        if n < 2 {
            v.iter_mut().for_each(|x| *x *= scale);
        }
    }

    fn transform_blocks(&self, v: &mut [f32]) {
        let scale = 1.0 / (self.block as f32).sqrt();
        let one = |b: &mut [f32]| Self::wht(b, scale);
        // Decode rows are a handful of blocks; rayon dispatch would dominate.
        if v.len() <= 1 << 16 {
            v.chunks_mut(self.block).for_each(one);
        } else {
            v.par_chunks_mut(self.block).for_each(one);
        }
    }

    /// `H · (signs ⊙ x)` per block for every row of `xs` (`[seq, cols]`).
    pub fn forward_rows(&self, xs: &[f32]) -> Vec<f32> {
        debug_assert_eq!(xs.len() % self.signs.len(), 0);
        let mut out = xs.to_vec();
        for row in out.chunks_exact_mut(self.signs.len()) {
            row.iter_mut().zip(&self.signs).for_each(|(v, s)| *v *= s);
        }
        self.transform_blocks(&mut out);
        out
    }

    /// `signs ⊙ H · w` in place: undoes `forward_rows` on one row.
    pub fn inverse_row(&self, w: &mut [f32]) {
        self.transform_blocks(w);
        w.iter_mut().zip(&self.signs).for_each(|(v, s)| *v *= s);
    }
}

/// Bits `i` of a 32-bit value to bits `2i` of a 64-bit one.
fn spread_bits(x: u32) -> u64 {
    let mut x = x as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// Even bits `2i` of a 64-bit value to bits `i` of a 32-bit one (inverse of `spread_bits`).
#[inline(always)]
fn compact_bits(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    ((x | (x >> 16)) & 0xFFFF_FFFF) as u32
}

/// `(sign, nonzero)` planes for 64 ternary weights from their 16 code bytes.
#[inline(always)]
fn ternary_planes(h0: u64, h1: u64) -> (u64, u64) {
    let sign = compact_bits(h0 >> 1) as u64 | (compact_bits(h1 >> 1) as u64) << 32;
    let zero = compact_bits(h0) as u64 | (compact_bits(h1) as u64) << 32;
    (sign, !zero)
}

impl QuantLinear {
    /// Consume MLX bytes directly: the packed words already are the code layout, so they
    /// become the weight buffer as-is. Exceptional affine groups (one f16-underflow
    /// embedding row in the shipped ternary pack) keep from_mlx's tensor-wide max-code
    /// scaling and rounding and have their codes rewritten in place.
    fn from_packed(
        mut packed: Vec<u8>,
        rows: usize,
        cols: usize,
        cfg: MlxQuantConfig,
        mut scales: Vec<f32>,
        biases: &[f32],
    ) -> Result<Self, LoadError> {
        let invalid =
            |why: &str| LoadError::UnsupportedFormat(format!("Bonsai packed tensor: {why}"));
        let group = cfg.group_size;
        if !matches!(cfg.bits, 1 | 2)
            || group == 0
            || !group.is_multiple_of(64)
            || (cfg.bits == 1 && !group.is_multiple_of(128))
            || cols == 0
            || !cols.is_multiple_of(group)
            || rows == 0
        {
            return Err(invalid(
                "requires bits 1/2 and columns divisible by a positive 64-aligned group (128 for 1-bit)",
            ));
        }
        let count = rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("shape overflow"))?;
        if packed.len() != count / 8 * cfg.bits as usize
            || scales.len() != count / group
            || biases.len() != scales.len()
        {
            return Err(invalid("packed bytes or affine parameter length mismatch"));
        }
        let ternary = cfg.bits == 2;
        let mut exceptional = Vec::new();
        for (index, (scale, &bias)) in scales.iter_mut().zip(biases).enumerate() {
            let expected = if ternary { -*scale } else { -*scale * 0.5 };
            if !scale.is_finite() || !bias.is_finite() || *scale < 0.0 || bias > 0.0 {
                return Err(invalid(
                    "expected finite nonnegative scale and nonpositive bias",
                ));
            }
            if bias != expected {
                exceptional.push((index, *scale, bias));
            }
            *scale = bias.abs();
        }
        if ternary && packed.par_iter().any(|b| b & (b >> 1) & 0x55 != 0) {
            return Err(invalid("reserved ternary code 3"));
        }
        if !exceptional.is_empty() {
            let per_byte = 8 / cfg.bits as usize;
            let mask = (1u8 << cfg.bits) - 1;
            let max_code = packed
                .par_iter()
                .map(|&b| {
                    (0..per_byte)
                        .map(|i| (b >> (i * cfg.bits as usize)) & mask)
                        .max()
                        .unwrap()
                })
                .max()
                .unwrap_or(0) as f32;
            for (index, scale, bias) in exceptional {
                let s_g = bias.abs().max((scale * max_code + bias).abs());
                scales[index] = s_g;
                for c in index * group..(index + 1) * group {
                    let shift = c % per_byte * cfg.bits as usize;
                    let code = (packed[c / per_byte] >> shift) & mask;
                    let val = ((scale * code as f32 + bias) / s_g.max(1e-30)).round() as i32;
                    let new = if ternary {
                        (val + 1) as u8
                    } else {
                        (val > 0) as u8
                    };
                    packed[c / per_byte] = (packed[c / per_byte] & !(mask << shift)) | new << shift;
                }
            }
        }
        Ok(Self::from_codes(rows, cols, group, ternary, packed, scales))
    }

    /// Build from packed codes in the MLX word order (see the struct docs). `scales` is
    /// `[rows * (cols / group)]`; ternary codes must not contain the reserved value 3.
    pub fn from_codes(
        rows: usize,
        cols: usize,
        group: usize,
        ternary: bool,
        codes: Vec<u8>,
        scales: Vec<f32>,
    ) -> Self {
        assert_eq!(cols % 64, 0, "cols must be a multiple of 64");
        assert_eq!(group % 64, 0, "group must be a multiple of 64");
        assert!(
            ternary || group.is_multiple_of(128),
            "binary group must be a multiple of 128"
        );
        let bytes_per_row = if ternary { cols / 4 } else { cols / 8 };
        assert_eq!(codes.len(), rows * bytes_per_row);
        assert_eq!(scales.len(), rows * (cols / group));
        Self {
            rows,
            cols,
            group,
            ternary,
            bytes_per_row,
            codes,
            scales,
            hadamard: None,
        }
    }

    /// Attach the folded rotation the weights were stored under (see [`Hadamard`]).
    pub fn set_hadamard(&mut self, block: usize, signs: Vec<f32>) -> Result<(), String> {
        if block == 0 || !block.is_power_of_two() || !self.cols.is_multiple_of(block) {
            return Err(format!(
                "Hadamard block {block} must be a power of two dividing {} columns",
                self.cols
            ));
        }
        if signs.len() != self.cols || signs.iter().any(|s| *s != 1.0 && *s != -1.0) {
            return Err(format!(
                "Hadamard signs must be ±1 per column ({})",
                self.cols
            ));
        }
        self.hadamard = Some(Hadamard { block, signs });
        Ok(())
    }

    pub fn hadamard(&self) -> Option<&Hadamard> {
        self.hadamard.as_ref()
    }

    pub fn from_mlx(t: &MlxQuantTensor) -> Self {
        let (rows, cols) = t.codes.dim();
        let group = t.group_size;
        let groups = cols / group;
        let words_per_row = cols / 64;
        let max_code = t.codes.iter().copied().max().unwrap_or(0) as f32;
        let ternary = max_code >= 2.0;
        let mut sign = vec![0u64; rows * words_per_row];
        let mut nonzero = if ternary {
            Some(vec![0u64; rows * words_per_row])
        } else {
            None
        };
        let mut scales = vec![0f32; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                let (scale, bias) = (t.scales[[r, g]], t.biases[[r, g]]);
                let s_g = bias.abs().max((scale * max_code + bias).abs());
                scales[r * groups + g] = s_g;
                for c in g * group..(g + 1) * group {
                    let val =
                        ((scale * t.codes[[r, c]] as f32 + bias) / s_g.max(1e-30)).round() as i32;
                    let idx = r * words_per_row + c / 64;
                    let bit = 1u64 << (c % 64);
                    if val > 0 {
                        sign[idx] |= bit;
                    }
                    if let Some(nz) = nonzero.as_mut() {
                        if val != 0 {
                            nz[idx] |= bit;
                        }
                    }
                }
            }
        }
        Self::from_planes(rows, cols, group, sign, nonzero, scales)
    }

    /// Build from bit-planes (`sign`: 1 = positive, 0 on zero lanes; `nonzero`: absent
    /// for binary), packing them into codes. `scales` is `[rows * (cols / group)]`.
    pub fn from_planes(
        rows: usize,
        cols: usize,
        group: usize,
        sign: Vec<u64>,
        nonzero: Option<Vec<u64>>,
        scales: Vec<f32>,
    ) -> Self {
        let ternary = nonzero.is_some();
        assert_eq!(cols % 64, 0, "cols must be a multiple of 64");
        assert_eq!(group % 64, 0, "group must be a multiple of 64");
        assert!(
            ternary || group.is_multiple_of(128),
            "binary group must be a multiple of 128"
        );
        let wpr = cols / 64;
        assert_eq!(sign.len(), rows * wpr);
        if let Some(nz) = &nonzero {
            assert_eq!(nz.len(), rows * wpr);
        }
        assert_eq!(scales.len(), rows * (cols / group));
        let bytes_per_row = if ternary { cols / 4 } else { cols / 8 };
        let mut codes = vec![0u8; rows * bytes_per_row];
        codes
            .par_chunks_mut(bytes_per_row)
            .enumerate()
            .for_each(|(r, row)| {
                for w in 0..wpr {
                    let s = sign[r * wpr + w];
                    match &nonzero {
                        None => row[w * 8..w * 8 + 8].copy_from_slice(&s.to_le_bytes()),
                        Some(nz) => {
                            let zero = !nz[r * wpr + w]; // code bit 0 marks a zero weight
                            for h in 0..2 {
                                let word = spread_bits((zero >> (32 * h)) as u32)
                                    | spread_bits((s >> (32 * h)) as u32) << 1;
                                row[w * 16 + h * 8..][..8].copy_from_slice(&word.to_le_bytes());
                            }
                        }
                    }
                }
            });
        Self::from_codes(rows, cols, group, ternary, codes, scales)
    }

    /// `(sign, nonzero)` bit-planes of 64-weight word `w` of row `r`.
    fn planes_word(&self, r: usize, w: usize) -> (u64, u64) {
        let row = &self.codes[r * self.bytes_per_row..(r + 1) * self.bytes_per_row];
        if self.ternary {
            let h0 = u64::from_le_bytes(row[w * 16..w * 16 + 8].try_into().unwrap());
            let h1 = u64::from_le_bytes(row[w * 16 + 8..w * 16 + 16].try_into().unwrap());
            ternary_planes(h0, h1)
        } else {
            (
                u64::from_le_bytes(row[w * 8..w * 8 + 8].try_into().unwrap()),
                u64::MAX,
            )
        }
    }

    fn groups(&self) -> usize {
        self.cols / self.group
    }

    /// Packed codes (see the struct docs), `rows * bytes_per_row`.
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// Per-group scales, `[rows * groups]`.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn is_ternary(&self) -> bool {
        self.ternary
    }

    /// Dequantised row `r` (used for the embedding table).
    pub fn row(&self, r: usize) -> Vec<f32> {
        let groups = self.groups();
        let mut out = vec![0f32; self.cols];
        for w in 0..self.cols / 64 {
            let (sign, nz) = self.planes_word(r, w);
            for i in 0..64 {
                if nz >> i & 1 != 0 {
                    let c = w * 64 + i;
                    let sc = self.scales[r * groups + c / self.group];
                    out[c] = if sign >> i & 1 != 0 { sc } else { -sc };
                }
            }
        }
        out
    }

    /// Portable reference `Σ_c W[r, c] x[c]`: walk set bits of `pos` / `neg` per word.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    pub(crate) fn row_dot_reference(&self, r: usize, x: &[f32]) -> f32 {
        let groups = self.groups();
        let wpg = self.group / 64;
        let mut acc = 0f32;
        for g in 0..groups {
            let mut gacc = 0f32;
            for w in g * wpg..(g + 1) * wpg {
                let (sign, nz) = self.planes_word(r, w);
                let xw = &x[w * 64..(w + 1) * 64];
                let (mut pos, mut neg) = (sign & nz, !sign & nz);
                while pos != 0 {
                    gacc += xw[pos.trailing_zeros() as usize];
                    pos &= pos - 1;
                }
                while neg != 0 {
                    gacc -= xw[neg.trailing_zeros() as usize];
                    neg &= neg - 1;
                }
            }
            acc += gacc * self.scales[r * groups + g];
        }
        acc
    }

    /// `x` in the basis the weights are stored in: rotated when the pack is Hadamard-folded,
    /// borrowed as-is otherwise. Modules sharing an input width share one sign vector, so
    /// one rotation can feed several `matmul_rotated` calls (checked at load).
    pub fn rotate_input<'a>(&self, x: &'a Array2<f32>) -> std::borrow::Cow<'a, Array2<f32>> {
        match &self.hadamard {
            None => std::borrow::Cow::Borrowed(x),
            Some(h) => {
                let _timer = ProfileTimer::new("hadamard_rotate");
                let x = x.as_standard_layout();
                let rows = h.forward_rows(x.as_slice().unwrap());
                std::borrow::Cow::Owned(Array2::from_shape_vec(x.dim(), rows).unwrap())
            }
        }
    }

    /// `y[t, r] = Σ_c W[r, c] x[t, c]` for `x: [seq, cols]`.
    pub fn matmul(&self, x: &Array2<f32>) -> Array2<f32> {
        self.matmul_rotated(&self.rotate_input(x))
    }

    /// [`matmul`](Self::matmul) for matrices sharing `x`'s width, rotation and packing (the
    /// loader checks the pairs the forward relies on): the input is rotated and int8-prepared
    /// once and all rows go out in one pool dispatch, which also balances the P/E tail.
    pub fn matmul_many(mats: &[&QuantLinear], x: &Array2<f32>) -> Vec<Array2<f32>> {
        let first = mats[0];
        debug_assert!(mats.iter().all(|m| m.cols == first.cols
            && m.group == first.group
            && m.ternary == first.ternary
            && m.hadamard == first.hadamard));
        let xr = first.rotate_input(x);
        #[cfg(target_arch = "aarch64")]
        if int8_activations() && std::arch::is_aarch64_feature_detected!("dotprod") {
            let _timer = ProfileTimer::new("matmul_inclusive");
            let seq = xr.nrows();
            let xr = xr.as_standard_layout();
            let (x8, xsc) = first.prep_i8(xr.as_slice().unwrap(), seq);
            let mut ys: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; m.rows * seq]).collect();
            let bases: Vec<usize> = ys.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
            let starts: Vec<usize> = mats
                .iter()
                .scan(0, |acc, m| {
                    let s = *acc;
                    *acc += m.rows;
                    Some(s)
                })
                .collect();
            let total = starts.last().unwrap() + mats.last().unwrap().rows;
            pool::global().run(total, min_rows_per_job(), &|r0, r1| {
                let mut r = r0;
                while r < r1 {
                    let i = starts.partition_point(|&s| s <= r) - 1;
                    let end = r1.min(starts[i] + mats[i].rows);
                    for g in r..end {
                        let lr = g - starts[i];
                        // SAFETY: rows are claimed exactly once, so these slices are
                        // disjoint and `ys` outlives the call.
                        let o = unsafe {
                            std::slice::from_raw_parts_mut(
                                (bases[i] as *mut f32).add(lr * seq),
                                seq,
                            )
                        };
                        mats[i].row_i8(lr, &x8, &xsc, o);
                    }
                    r = end;
                }
            });
            return ys
                .into_iter()
                .zip(mats)
                .map(|(v, m)| Self::assemble(v, m.rows, seq))
                .collect();
        }
        mats.iter().map(|m| m.matmul_rotated(&xr)).collect()
    }

    /// [`matmul`](Self::matmul) on an input already passed through [`rotate_input`](Self::rotate_input).
    pub fn matmul_rotated(&self, x: &Array2<f32>) -> Array2<f32> {
        let _timer = ProfileTimer::new("matmul_inclusive");
        assert_eq!(x.ncols(), self.cols, "matmul: input width mismatch");
        let seq = x.nrows();
        let x = x.as_standard_layout();
        let xs = x.as_slice().unwrap();
        #[cfg(target_arch = "aarch64")]
        if int8_activations() && std::arch::is_aarch64_feature_detected!("dotprod") {
            return self.matmul_i8(xs, seq);
        }
        // -x up front: the kernel then picks x / -x per lane with one select.
        let xneg: Vec<f32> = xs.iter().map(|v| -v).collect();
        let xneg = xneg.as_slice();
        self.rows_par(seq, |r, out| self.row_dot(r, xs, xneg, out))
    }

    /// Run `f(r, out)` for every row (`out` = that row's `seq` outputs) in parallel and
    /// assemble `[seq, rows]`.
    fn rows_par(&self, seq: usize, f: impl Fn(usize, &mut [f32]) + Sync) -> Array2<f32> {
        // Row-major [rows, seq] so rayon can split rows dynamically (P/E cores differ
        // ~3x in NEON throughput; static chunks would wait on the slowest core).
        let mut ys = vec![0f32; self.rows * seq];
        // Rayon dispatch costs ~70 µs/call on 18 workers; below ~1M weights (the 48-row
        // GDN control projections, 96 calls/step) a single thread is faster.
        if self.rows * self.cols <= 1 << 20 {
            ys.chunks_mut(seq).enumerate().for_each(|(r, o)| f(r, o));
        } else {
            let base = ys.as_mut_ptr() as usize;
            pool::global().run(self.rows, min_rows_per_job(), &|r0, r1| {
                for r in r0..r1 {
                    // SAFETY: rows are claimed exactly once, so these slices are disjoint
                    // and `ys` outlives the call.
                    let o = unsafe {
                        std::slice::from_raw_parts_mut((base as *mut f32).add(r * seq), seq)
                    };
                    f(r, o);
                }
            });
        }
        Self::assemble(ys, self.rows, seq)
    }

    /// Row-major `[rows, seq]` partial outputs to `[seq, rows]`.
    fn assemble(ys: Vec<f32>, rows: usize, seq: usize) -> Array2<f32> {
        let out = if seq == 1 {
            ys
        } else {
            (0..seq * rows)
                .map(|i| ys[(i % rows) * seq + i / rows])
                .collect()
        };
        Array2::from_shape_vec((seq, rows), out).unwrap()
    }

    /// int8-activation matmul: per-group absmax quantisation of `x`, lanes permuted to
    /// the order `neon::row_dot_i8` expands codes in. Public for drift tests.
    #[cfg(target_arch = "aarch64")]
    pub fn matmul_i8(&self, xs: &[f32], seq: usize) -> Array2<f32> {
        let (x8, xsc) = self.prep_i8(xs, seq);
        self.rows_par(seq, |r, out| self.row_i8(r, &x8, &xsc, out))
    }

    /// Per-group absmax int8 quantisation of `xs` (`[seq, cols]`), lanes permuted to the
    /// order `neon::row_dot_i8` expands codes in: `(x8, per-group scales)`.
    #[cfg(target_arch = "aarch64")]
    fn prep_i8(&self, xs: &[f32], seq: usize) -> (Vec<i8>, Vec<f32>) {
        let prep_timer = ProfileTimer::new("activation_i8_subset");
        let (cols, group, groups) = (self.cols, self.group, self.groups());
        // Table lookups emit chunk c, lane b = weight 4b + c (ternary, per 64) or
        // chunk k, lane b = weight 8b + k (binary, per 128).
        let (blk, perm): (usize, [usize; 128]) = if self.ternary {
            (64, std::array::from_fn(|l| (l % 4) * 16 + l / 4))
        } else {
            (128, std::array::from_fn(|l| (l % 8) * 16 + l / 8))
        };
        let mut x8 = vec![0i8; seq * cols];
        let mut xsc = vec![0f32; seq * groups];
        let (x8_ptr, xsc_ptr) = (x8.as_mut_ptr() as usize, xsc.as_mut_ptr() as usize);
        // One job per (token, group) block of 8 groups.
        let prep = |j0: usize, j1: usize| {
            for j in j0..j1 {
                let (s, g) = (j / groups, j % groups);
                let src = &xs[s * cols + g * group..s * cols + (g + 1) * group];
                let m = src.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                // SAFETY: each (s, g) block is claimed exactly once, so the slices are
                // disjoint and the buffers outlive the call.
                let (dst, sc) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            (x8_ptr as *mut i8).add(s * cols + g * group),
                            group,
                        ),
                        &mut *(xsc_ptr as *mut f32).add(s * groups + g),
                    )
                };
                *sc = m / 127.0;
                for (b, block) in src.chunks_exact(blk).enumerate() {
                    let dst = &mut dst[b * blk..(b + 1) * blk];
                    for (l, v) in block.iter().enumerate() {
                        dst[perm[l]] = (v * inv).round() as i8;
                    }
                }
            }
        };
        // Serial when the whole prep is smaller than a pool dispatch is worth
        // (a decode row of 5120 floats takes ~5 µs).
        if seq * cols >= 1 << 16 {
            pool::global().run(seq * groups, 8, &prep);
        } else {
            prep(0, seq * groups);
        }
        drop(prep_timer);
        (x8, xsc)
    }

    /// One weight row against every prepared token: `out[t] = W[r] · x8[t]`.
    #[cfg(target_arch = "aarch64")]
    fn row_i8(&self, r: usize, x8: &[i8], xsc: &[f32], out: &mut [f32]) {
        let (cols, group, groups) = (self.cols, self.group, self.groups());
        let bpr = self.bytes_per_row;

        let codes = &self.codes[r * bpr..(r + 1) * bpr];
        let scales = &self.scales[r * groups..(r + 1) * groups];
        // SAFETY: dotprod checked by the caller; slice lengths consistent by construction.
        let mut s0 = 0;
        while s0 < out.len() {
            let n = (out.len() - s0).min(4);
            let x8 = &x8[s0 * cols..(s0 + n) * cols];
            let xsc = &xsc[s0 * groups..(s0 + n) * groups];
            let o = &mut out[s0..s0 + n];
            unsafe {
                block_dispatch!(
                    row_dot_i8,
                    self.ternary,
                    n,
                    codes,
                    scales,
                    x8,
                    xsc,
                    group,
                    cols,
                    groups,
                    o
                );
            }
            s0 += n;
        }
    }

    fn row_dot(&self, r: usize, x: &[f32], xneg: &[f32], out: &mut [f32]) {
        let groups = self.groups();
        let codes = &self.codes[r * self.bytes_per_row..(r + 1) * self.bytes_per_row];
        let scales = &self.scales[r * groups..(r + 1) * groups];
        let cols = self.cols;
        #[cfg(target_arch = "aarch64")]
        {
            let mut s0 = 0;
            while s0 < out.len() {
                let n = (out.len() - s0).min(4);
                let xs = &x[s0 * cols..(s0 + n) * cols];
                let xn = &xneg[s0 * cols..(s0 + n) * cols];
                let o = &mut out[s0..s0 + n];
                // SAFETY: NEON is baseline on aarch64; slice lengths consistent by construction.
                unsafe {
                    block_dispatch!(
                        row_dot,
                        self.ternary,
                        n,
                        codes,
                        scales,
                        xs,
                        xn,
                        self.group,
                        cols,
                        o
                    );
                }
                s0 += n;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (xneg, codes, scales);
            for (s, o) in out.iter_mut().enumerate() {
                *o = self.row_dot_reference(r, &x[s * cols..(s + 1) * cols]);
            }
        }
    }
}

/// Call `neon::$k::<TERNARY, N>(codes, ...)` for the runtime alphabet and block size `n ∈ 1..=4`.
#[cfg(target_arch = "aarch64")]
macro_rules! block_dispatch {
    ($k:ident, $ternary:expr, $n:expr, $($a:expr),*) => {
        match ($ternary, $n) {
            (true, 1) => neon::$k::<true, 1>($($a),*),
            (true, 2) => neon::$k::<true, 2>($($a),*),
            (true, 3) => neon::$k::<true, 3>($($a),*),
            (true, _) => neon::$k::<true, 4>($($a),*),
            (false, 1) => neon::$k::<false, 1>($($a),*),
            (false, 2) => neon::$k::<false, 2>($($a),*),
            (false, 3) => neon::$k::<false, 3>($($a),*),
            (false, _) => neon::$k::<false, 4>($($a),*),
        }
    };
}
#[cfg(target_arch = "aarch64")]
use block_dispatch;

#[cfg(target_arch = "aarch64")]
mod neon {
    // Kernels index const-size register arrays by loop counter on purpose (full unroll).
    #![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    use std::arch::aarch64::*;

    use super::ternary_planes;

    /// `vtstq_u32` as a single `cmtst`; LLVM otherwise emits `and` + `cmeq #0`.
    #[inline(always)]
    unsafe fn cmtst(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        let r: uint32x4_t;
        std::arch::asm!(
            "cmtst {r:v}.4s, {a:v}.4s, {b:v}.4s",
            r = lateout(vreg) r, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        r
    }

    /// `vdotq_s32` (unstable in std): `acc[i] += Σ_{j<4} a[4i+j] * b[4i+j]`.
    #[inline(always)]
    unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        acc
    }

    /// `(sign, nonzero)` planes of 64-weight word `w` of a packed code row.
    #[inline(always)]
    unsafe fn planes<const TERNARY: bool>(codes: &[u8], w: usize) -> (u64, u64) {
        if TERNARY {
            let p = codes.as_ptr().add(w * 16) as *const u64;
            ternary_planes(p.read_unaligned(), p.add(1).read_unaligned())
        } else {
            let p = codes.as_ptr().add(w * 8) as *const u64;
            (p.read_unaligned(), u64::MAX)
        }
    }

    /// Exact f32: one packed row against `N ≤ 4` token rows of `x` (`x`/`xneg`: `N * cols`
    /// floats, `out`: `N`). Planes come from scalar bit compaction (integer ports, off the
    /// NEON critical path); bits become lane masks via `cmtst` once per 4 lanes, shared by
    /// all `N` tokens; per token the sign picks `x`/`xneg` with one `vbsl`, `nz` zeroes with
    /// `vand`, then `fadd`. Ternary: 5 NEON ops per 4 lanes at N=1, ~3.5 at N=4. `4 / N`
    /// accumulators per token hide add latency. Summation order differs from the reference.
    ///
    /// # Safety
    /// `codes` holds `scales.len() * group` weights, `x`/`xneg` `N * cols` floats with
    /// `cols >= scales.len() * group`.
    #[target_feature(enable = "neon")]
    pub unsafe fn row_dot<const TERNARY: bool, const N: usize>(
        codes: &[u8],
        scales: &[f32],
        x: &[f32],
        xneg: &[f32],
        group: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        const { assert!(N >= 1 && N <= 4) };
        let wpg = group / 64;
        let words = scales.len() * wpg;
        debug_assert!(codes.len() >= words * if TERNARY { 16 } else { 8 });
        debug_assert!(cols >= words * 64 && x.len() >= N * cols && xneg.len() >= N * cols);
        debug_assert!(out.len() >= N);
        let a = 4 / N;
        // sel[i] selects bits 4i..4i+3 of a 32-bit half-word, one per lane, for cmtst.
        let sel: [uint32x4_t; 8] = std::array::from_fn(|i| {
            let b = 1u32 << (4 * i);
            vld1q_u32([b, b << 1, b << 2, b << 3].as_ptr())
        });
        let zero = vdupq_n_f32(0.0);
        let mut tot = [zero; N];
        for (g, &scale) in scales.iter().enumerate() {
            let mut acc = [[zero; 4]; N];
            for w in g * wpg..(g + 1) * wpg {
                let (sign, nzw) = planes::<TERNARY>(codes, w);
                // Zero lanes have sign 0, so `neg` is set there too; `nz` masks them.
                let neg = !sign;
                for half in 0..2 {
                    let negd = vdupq_n_u32((neg >> (32 * half)) as u32);
                    let nzd = vdupq_n_u32((nzw >> (32 * half)) as u32);
                    for i in 0..8 {
                        let off = w * 64 + half * 32 + i * 4;
                        let mneg = cmtst(negd, sel[i]);
                        let keep = cmtst(nzd, sel[i]);
                        for j in 0..N {
                            let xv = vld1q_f32(x.as_ptr().add(j * cols + off));
                            let nv = vld1q_f32(xneg.as_ptr().add(j * cols + off));
                            let mut v = vbslq_f32(mneg, nv, xv);
                            if TERNARY {
                                v = vreinterpretq_f32_u32(vandq_u32(
                                    vreinterpretq_u32_f32(v),
                                    keep,
                                ));
                            }
                            acc[j][i % a] = vaddq_f32(acc[j][i % a], v);
                        }
                    }
                }
            }
            for j in 0..N {
                let gs = vaddq_f32(
                    vaddq_f32(acc[j][0], acc[j][1]),
                    vaddq_f32(acc[j][2], acc[j][3]),
                );
                tot[j] = vfmaq_n_f32(tot[j], gs, scale);
            }
        }
        for j in 0..N {
            *out.get_unchecked_mut(j) = vaddvq_f32(tot[j]);
        }
    }

    /// int8 for `N ≤ 4` tokens: `x8` holds `N` permuted int8 activation rows (`N * cols`),
    /// `xs` their per-group scales (`N * groups`). Each 16-byte code block is expanded once
    /// with nibble table lookups — ternary: 64 weights, `t_c = tbl(T_c, nibble)` for the two
    /// codes of a nibble (chunk c, lane b = weight 4b + c), 6 ops; binary: 128 weights,
    /// 8 lookups (chunk k, lane b = weight 8b + k), 10 ops — then one `sdot` per token per
    /// chunk. ≈2.5 ops per 16 weights at N=1 (ternary), ≈1.4 at N=4.
    ///
    /// # Safety
    /// `codes` holds `scales.len() * group` weights, `x8` `N * cols` bytes with
    /// `cols >= scales.len() * group`, `xs` `N * groups` scales; caller checked `dotprod`.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn row_dot_i8<const TERNARY: bool, const N: usize>(
        codes: &[u8],
        scales: &[f32],
        x8: &[i8],
        xs: &[f32],
        group: usize,
        cols: usize,
        groups: usize,
        out: &mut [f32],
    ) {
        const { assert!(N >= 1 && N <= 4) };
        // Weights per 16-byte block and blocks per group.
        let blk = if TERNARY { 64 } else { 128 };
        let bpg = group / blk;
        debug_assert!(codes.len() >= scales.len() * bpg * 16);
        debug_assert!(cols >= scales.len() * group && x8.len() >= N * cols);
        debug_assert!(xs.len() >= N * groups && out.len() >= N);
        let a = 4 / N;
        // Ternary: T0 maps a nibble to t of its low code, T1 of its high code (code 3 → 0).
        // Binary: T_k maps a nibble to ±1 from bit k.
        let table = |f: &dyn Fn(u8) -> i8| -> int8x16_t {
            let m: [i8; 16] = std::array::from_fn(|n| f(n as u8));
            vld1q_s8(m.as_ptr())
        };
        let t_of = |c: u8| -> i8 {
            if c == 3 {
                0
            } else {
                c as i8 - 1
            }
        };
        let tabs: [int8x16_t; 4] = if TERNARY {
            let t0 = table(&|n| t_of(n & 3));
            let t1 = table(&|n| t_of(n >> 2));
            [t0, t1, t0, t1]
        } else {
            std::array::from_fn(|k| table(&|n| if n >> k & 1 != 0 { 1 } else { -1 }))
        };
        let low = vdupq_n_u8(0x0F);
        let zero = vdupq_n_s32(0);
        let mut tot = [vdupq_n_f32(0.0); N];
        for (g, &scale) in scales.iter().enumerate() {
            let mut acc = [[zero; 4]; N];
            for b in g * bpg..(g + 1) * bpg {
                let bytes = vld1q_u8(codes.as_ptr().add(b * 16));
                let lo = vandq_u8(bytes, low);
                let hi = vshrq_n_u8::<4>(bytes);
                // Ternary: [T0(lo), T1(lo), T0(hi), T1(hi)]; binary: [T0..T3](lo), [T0..T3](hi).
                let t: [int8x16_t; 8] = if TERNARY {
                    let z = vdupq_n_s8(0);
                    [
                        vqtbl1q_s8(tabs[0], lo),
                        vqtbl1q_s8(tabs[1], lo),
                        vqtbl1q_s8(tabs[2], hi),
                        vqtbl1q_s8(tabs[3], hi),
                        z,
                        z,
                        z,
                        z,
                    ]
                } else {
                    [
                        vqtbl1q_s8(tabs[0], lo),
                        vqtbl1q_s8(tabs[1], lo),
                        vqtbl1q_s8(tabs[2], lo),
                        vqtbl1q_s8(tabs[3], lo),
                        vqtbl1q_s8(tabs[0], hi),
                        vqtbl1q_s8(tabs[1], hi),
                        vqtbl1q_s8(tabs[2], hi),
                        vqtbl1q_s8(tabs[3], hi),
                    ]
                };
                let chunks = if TERNARY { 4 } else { 8 };
                for j in 0..N {
                    let xp = x8.as_ptr().add(j * cols + b * blk);
                    for k in 0..chunks {
                        acc[j][k % a] = sdot(acc[j][k % a], t[k], vld1q_s8(xp.add(k * 16)));
                    }
                }
            }
            for j in 0..N {
                let sum = vaddq_s32(
                    vaddq_s32(acc[j][0], acc[j][1]),
                    vaddq_s32(acc[j][2], acc[j][3]),
                );
                let sc = scale * *xs.get_unchecked(j * groups + g);
                tot[j] = vfmaq_n_f32(tot[j], vcvtq_f32_s32(sum), sc);
            }
        }
        for j in 0..N {
            *out.get_unchecked_mut(j) = vaddvq_f32(tot[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

/// A projection that is packed (Bonsai 1: everything) or kept dense (Bonsai 2: the GDN
/// control projections `in_proj_a` / `in_proj_b`, `[rows, cols]` f32).
pub enum Proj {
    Quant(QuantLinear),
    Dense(Array2<f32>),
}

impl Proj {
    /// `y[t, r] = Σ_c W[r, c] x[t, c]`.
    pub fn matmul(&self, x: &Array2<f32>) -> Array2<f32> {
        match self {
            Proj::Quant(q) => q.matmul(x),
            Proj::Dense(w) => {
                let _timer = ProfileTimer::new("dense_proj");
                let (rows, cols) = w.dim();
                assert_eq!(x.ncols(), cols, "dense matmul: input width mismatch");
                let seq = x.nrows();
                let x = x.as_standard_layout();
                let (xs, ws) = (x.as_slice().unwrap(), w.as_slice().unwrap());
                // Row-major [seq, rows]; 8 accumulators so the reduction vectorises.
                let mut ys = vec![0f32; seq * rows];
                let base = ys.as_mut_ptr() as usize;
                pool::global().run(rows, 8, &|r0, r1| {
                    for r in r0..r1 {
                        let wr = &ws[r * cols..(r + 1) * cols];
                        for (t, xt) in xs.chunks_exact(cols).enumerate() {
                            let mut acc = [0f32; 8];
                            for (a, b) in wr.chunks_exact(8).zip(xt.chunks_exact(8)) {
                                for l in 0..8 {
                                    acc[l] += a[l] * b[l];
                                }
                            }
                            let tail = cols / 8 * 8;
                            let dot = acc.iter().sum::<f32>()
                                + wr[tail..]
                                    .iter()
                                    .zip(&xt[tail..])
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>();
                            // SAFETY: (t, r) is written by exactly one job; `ys` outlives the call.
                            unsafe { *(base as *mut f32).add(t * rows + r) = dot };
                        }
                    }
                });
                Array2::from_shape_vec((seq, rows), ys).unwrap()
            }
        }
    }

    pub fn as_quant(&self) -> Option<&QuantLinear> {
        match self {
            Proj::Quant(q) => Some(q),
            Proj::Dense(_) => None,
        }
    }
}

pub struct GdnLayer {
    pub in_proj_qkv: QuantLinear,
    pub in_proj_z: QuantLinear,
    pub in_proj_b: Proj,
    pub in_proj_a: Proj,
    /// `[conv_dim, kernel]`
    pub conv1d: Array2<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub out_proj: QuantLinear,
}

pub struct AttnLayer {
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: QuantLinear,
    pub o_proj: QuantLinear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub enum Mixer {
    Gdn(GdnLayer),
    Attn(AttnLayer),
}

pub struct BonsaiLayer {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub mixer: Mixer,
    pub gate_proj: QuantLinear,
    pub up_proj: QuantLinear,
    pub down_proj: QuantLinear,
}

pub struct BonsaiModel {
    pub config: BonsaiConfig,
    pub embed_tokens: QuantLinear,
    pub layers: Vec<BonsaiLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: Option<QuantLinear>,
}

/// Preallocated KV cache for one attention layer: `[len, width]` rows of keys and values,
/// capacity doubling on append (no per-token reallocation or concatenation).
#[derive(Default)]
pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    pub len: usize,
    pub width: usize,
}

impl KvCache {
    pub fn append(&mut self, k_new: &Array2<f32>, v_new: &Array2<f32>) {
        let (n, w) = k_new.dim();
        assert_eq!(v_new.dim(), (n, w));
        if self.width == 0 {
            self.width = w;
        }
        assert_eq!(w, self.width);
        let need = (self.len + n) * w;
        if self.k.capacity() < need {
            let cap = need.max(2 * self.k.capacity()).max(256 * w);
            self.k.reserve(cap - self.k.len());
            self.v.reserve(cap - self.v.len());
        }
        self.k
            .extend_from_slice(k_new.as_standard_layout().as_slice().unwrap());
        self.v
            .extend_from_slice(v_new.as_standard_layout().as_slice().unwrap());
        self.len += n;
    }

    /// All cached keys, `[len, width]` row-major.
    pub fn keys(&self) -> &[f32] {
        &self.k
    }

    /// All cached values, `[len, width]` row-major.
    pub fn values(&self) -> &[f32] {
        &self.v
    }

    pub fn key(&self, j: usize) -> &[f32] {
        &self.k[j * self.width..(j + 1) * self.width]
    }

    pub fn value(&self, j: usize) -> &[f32] {
        &self.v[j * self.width..(j + 1) * self.width]
    }
}

/// Per-layer recurrent / cache state for incremental decoding.
/// Named intermediate activations (first layer only), for parity debugging.
pub type Trace = Vec<(String, Array2<f32>)>;

pub struct BonsaiState {
    /// GDN: last `kernel-1` conv inputs `[kernel-1, conv_dim]` and SSM state
    /// `[num_v_heads, dk, dv]` (flattened).
    gdn: Vec<Option<(Array2<f32>, Vec<f32>)>>,
    /// Attention: cached post-norm, post-RoPE K and V `[t, n_kv * head_dim]`.
    kv: Vec<KvCache>,
    pub pos: usize,
}

impl BonsaiState {
    /// Layer `i`'s GDN state: conv inputs `[kernel-1, conv_dim]` and SSM `[hv * dk * dv]`.
    pub fn gdn(&self, i: usize) -> Option<(&Array2<f32>, &[f32])> {
        self.gdn[i].as_ref().map(|(c, s)| (c, s.as_slice()))
    }

    pub fn kv(&self, i: usize) -> &KvCache {
        &self.kv[i]
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

struct BonsaiLoader {
    file: std::cell::RefCell<fs::File>,
    header: std::collections::HashMap<String, TensorInfo>,
    data_start: u64,
}

impl BonsaiLoader {
    fn open(path: &Path) -> Result<Self, LoadError> {
        let (header, data_start) = read_header_pub(path)?;
        Ok(Self {
            file: std::cell::RefCell::new(fs::File::open(path)?),
            header,
            data_start,
        })
    }

    fn info(&self, name: &str) -> Result<&TensorInfo, LoadError> {
        self.header
            .get(name)
            .ok_or_else(|| LoadError::MissingWeight(name.into()))
    }

    fn bytes(&self, info: &TensorInfo) -> Result<Vec<u8>, LoadError> {
        read_tensor_bytes_pub(&mut self.file.borrow_mut(), info, self.data_start)
    }

    fn floats(&self, info: &TensorInfo) -> Result<Vec<f32>, LoadError> {
        bytes_to_f32_vec_pub(&self.bytes(info)?, info.dtype, info.n_elements())
    }

    /// `block`: the Hadamard block `config.modules` declares for `base`, if any; the pack
    /// must then carry `<base>.signs`.
    fn quantized(
        &self,
        base: &str,
        cfg: MlxQuantConfig,
        block: Option<usize>,
    ) -> Result<QuantLinear, LoadError> {
        let w = self.info(&format!("{base}.weight"))?;
        let s = self.info(&format!("{base}.scales"))?;
        let b = self.info(&format!("{base}.biases"))?;
        if w.dtype != Dtype::U32
            || w.shape.len() != 2
            || !matches!(cfg.bits, 1 | 2)
            || cfg.group_size == 0
        {
            return Err(LoadError::UnsupportedFormat(format!(
                "{base}: expected 2-D U32, bits 1/2, positive group"
            )));
        }
        let rows = w.shape[0];
        let cols = w.shape[1]
            .checked_mul(32 / cfg.bits as usize)
            .ok_or_else(|| LoadError::UnsupportedFormat(format!("{base}: shape overflow")))?;
        let expected = vec![rows, cols / cfg.group_size];
        for (suffix, info) in [("scales", s), ("biases", b)] {
            if info.shape != expected {
                return Err(LoadError::ShapeMismatch {
                    name: format!("{base}.{suffix}"),
                    expected: expected.clone(),
                    found: info.shape.clone(),
                });
            }
        }
        let mut q = QuantLinear::from_packed(
            self.bytes(w)?,
            rows,
            cols,
            cfg,
            self.floats(s)?,
            &self.floats(b)?,
        )
        .map_err(|e| LoadError::UnsupportedFormat(format!("{base}: {e}")))?;
        let signs = format!("{base}.signs");
        match (block, self.header.get(&signs)) {
            (None, None) => {}
            (Some(block), Some(info)) => q
                .set_hadamard(block, self.floats(info)?)
                .map_err(|e| LoadError::UnsupportedFormat(format!("{base}: {e}")))?,
            (Some(_), None) => return Err(LoadError::MissingWeight(signs)),
            (None, Some(_)) => {
                return Err(LoadError::UnsupportedFormat(format!(
                    "{signs} present but config.modules declares no Hadamard block"
                )))
            }
        }
        Ok(q)
    }

    /// Packed (`U32` codes) or dense float projection, by the stored dtype.
    fn projection(
        &self,
        base: &str,
        cfg: MlxQuantConfig,
        block: Option<usize>,
    ) -> Result<Proj, LoadError> {
        let w = self.info(&format!("{base}.weight"))?;
        if w.dtype == Dtype::U32 {
            return self.quantized(base, cfg, block).map(Proj::Quant);
        }
        if w.shape.len() != 2 || block.is_some() {
            return Err(LoadError::UnsupportedFormat(format!(
                "{base}: dense projection must be 2-D and unrotated"
            )));
        }
        let data = self.floats(w)?;
        Array2::from_shape_vec((w.shape[0], w.shape[1]), data)
            .map(Proj::Dense)
            .map_err(|e| LoadError::UnsupportedFormat(format!("{base}: {e}")))
    }
}

fn load_1d(loader: &BonsaiLoader, name: &str) -> Result<Vec<f32>, LoadError> {
    let info = loader.info(name)?;
    if info.shape.len() != 1 {
        return Err(LoadError::UnsupportedFormat(format!(
            "{name}: expected 1-D tensor"
        )));
    }
    loader.floats(info)
}

fn load_conv1d(loader: &BonsaiLoader, name: &str) -> Result<Array2<f32>, LoadError> {
    let info = loader.info(name)?;
    // MLX layout [C, K, 1]
    if info.shape.len() != 3 || info.shape[2] != 1 {
        return Err(LoadError::ShapeMismatch {
            name: name.to_string(),
            expected: vec![0, 0, 1],
            found: info.shape.clone(),
        });
    }
    let v = loader.floats(info)?;
    Array2::from_shape_vec((info.shape[0], info.shape[1]), v)
        .map_err(|e| LoadError::UnsupportedFormat(e.to_string()))
}

impl BonsaiModel {
    /// Load the first `max_layers` (or all) decoder layers. `lm_head` is only
    /// loaded when all layers are.
    pub fn load(dir: &Path, max_layers: Option<usize>) -> Result<Self, LoadError> {
        let config = BonsaiConfig::from_json(&fs::read_to_string(dir.join("config.json"))?)
            .map_err(LoadError::UnsupportedFormat)?;
        let file = BonsaiLoader::open(&dir.join("model.safetensors"))?;
        let q = config.quant;
        let ql = |name: &str| -> Result<QuantLinear, LoadError> {
            file.quantized(name, q, config.hadamard_blocks.get(name).copied())
        };
        let pj = |name: &str| -> Result<Proj, LoadError> {
            file.projection(name, q, config.hadamard_blocks.get(name).copied())
        };
        let n_layers = max_layers.map_or(config.num_hidden_layers, |m| {
            m.min(config.num_hidden_layers)
        });
        let embed_tokens = ql("language_model.model.embed_tokens")?;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("language_model.model.layers.{i}");
            let mixer = if config.layer_is_linear[i] {
                Mixer::Gdn(GdnLayer {
                    in_proj_qkv: ql(&format!("{p}.linear_attn.in_proj_qkv"))?,
                    in_proj_z: ql(&format!("{p}.linear_attn.in_proj_z"))?,
                    in_proj_b: pj(&format!("{p}.linear_attn.in_proj_b"))?,
                    in_proj_a: pj(&format!("{p}.linear_attn.in_proj_a"))?,
                    conv1d: load_conv1d(&file, &format!("{p}.linear_attn.conv1d.weight"))?,
                    a_log: load_1d(&file, &format!("{p}.linear_attn.A_log"))?,
                    dt_bias: load_1d(&file, &format!("{p}.linear_attn.dt_bias"))?,
                    norm_weight: load_1d(&file, &format!("{p}.linear_attn.norm.weight"))?,
                    out_proj: ql(&format!("{p}.linear_attn.out_proj"))?,
                })
            } else {
                Mixer::Attn(AttnLayer {
                    q_proj: ql(&format!("{p}.self_attn.q_proj"))?,
                    k_proj: ql(&format!("{p}.self_attn.k_proj"))?,
                    v_proj: ql(&format!("{p}.self_attn.v_proj"))?,
                    o_proj: ql(&format!("{p}.self_attn.o_proj"))?,
                    q_norm: load_1d(&file, &format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: load_1d(&file, &format!("{p}.self_attn.k_norm.weight"))?,
                })
            };
            layers.push(BonsaiLayer {
                input_layernorm: load_1d(&file, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: load_1d(
                    &file,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                mixer,
                gate_proj: ql(&format!("{p}.mlp.gate_proj"))?,
                up_proj: ql(&format!("{p}.mlp.up_proj"))?,
                down_proj: ql(&format!("{p}.mlp.down_proj"))?,
            });
        }
        for (i, layer) in layers.iter().enumerate() {
            let shared: &[(&str, &QuantLinear, &QuantLinear)] = match &layer.mixer {
                Mixer::Gdn(g) => &[("in_proj_qkv/in_proj_z", &g.in_proj_qkv, &g.in_proj_z)],
                Mixer::Attn(a) => &[
                    ("q_proj/k_proj", &a.q_proj, &a.k_proj),
                    ("q_proj/v_proj", &a.q_proj, &a.v_proj),
                ],
            };
            for (what, a, b) in
                shared
                    .iter()
                    .chain([&("gate_proj/up_proj", &layer.gate_proj, &layer.up_proj)])
            {
                // The forward rotates a shared input once for these pairs.
                if a.hadamard() != b.hadamard() {
                    return Err(LoadError::UnsupportedFormat(format!(
                        "layer {i}: {what} disagree on the Hadamard rotation"
                    )));
                }
            }
        }
        let final_norm = load_1d(&file, "language_model.model.norm.weight")?;
        let lm_head = if n_layers == config.num_hidden_layers {
            Some(ql("language_model.lm_head")?)
        } else {
            None
        };
        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    pub fn new_state(&self) -> BonsaiState {
        BonsaiState {
            gdn: (0..self.layers.len()).map(|_| None).collect(),
            kv: (0..self.layers.len()).map(|_| KvCache::default()).collect(),
            pos: 0,
        }
    }

    // -----------------------------------------------------------------------
    // Forward
    // -----------------------------------------------------------------------

    pub fn embed(&self, tokens: &[u32]) -> Array2<f32> {
        let mut h = Array2::zeros((tokens.len(), self.config.hidden_size));
        for (i, &t) in tokens.iter().enumerate() {
            let mut row = self.embed_tokens.row(t as usize);
            if let Some(hd) = self.embed_tokens.hadamard() {
                hd.inverse_row(&mut row);
            }
            h.row_mut(i).assign(&ndarray::Array1::from_vec(row));
        }
        h
    }

    /// Run `tokens` at positions `state.pos..` through the loaded layers,
    /// updating `state`. Returns the hidden state after the last loaded layer
    /// (pre final norm). `layer_outputs`, if given, receives every layer output.
    pub fn forward_hidden(
        &self,
        tokens: &[u32],
        state: &mut BonsaiState,
        mut layer_outputs: Option<&mut Vec<Array2<f32>>>,
        mut trace: Option<&mut Trace>,
    ) -> Array2<f32> {
        let mut h = self.embed(tokens);
        for (i, layer) in self.layers.iter().enumerate() {
            let mut tr = if i == 0 { trace.as_deref_mut() } else { None };
            let normed = rms_norm(&h, &layer.input_layernorm, self.config.rms_norm_eps);
            if let Some(tr) = tr.as_mut() {
                tr.push(("x_norm".into(), normed.clone()));
            }
            let mixed = match &layer.mixer {
                Mixer::Gdn(g) => self.gdn_forward(g, &normed, &mut state.gdn[i], tr.as_deref_mut()),
                Mixer::Attn(a) => self.attn_forward(a, &normed, &mut state.kv[i], state.pos, i),
            };
            h += &mixed;
            if let Some(tr) = tr.as_deref_mut() {
                tr.push(("mix_out".into(), mixed.clone()));
                tr.push(("h_mid".into(), h.clone()));
            }
            let normed = rms_norm(
                &h,
                &layer.post_attention_layernorm,
                self.config.rms_norm_eps,
            );
            let mut gu = QuantLinear::matmul_many(&[&layer.gate_proj, &layer.up_proj], &normed);
            let up = gu.pop().unwrap();
            let mut gate = gu.pop().unwrap();
            let elementwise_timer = ProfileTimer::new("mlp_elementwise");
            gate.mapv_inplace(silu);
            drop(elementwise_timer);
            let elementwise_timer = ProfileTimer::new("mlp_elementwise");
            let inner = gate * up;
            drop(elementwise_timer);
            let mlp_out = layer.down_proj.matmul(&inner);
            h += &mlp_out;
            if let Some(tr) = tr {
                tr.push(("mlp_out".into(), mlp_out));
                tr.push(("h_out".into(), h.clone()));
            }
            if let Some(outs) = layer_outputs.as_deref_mut() {
                outs.push(h.clone());
            }
        }
        state.pos += tokens.len();
        h
    }

    /// Logits `[seq, vocab]` for `tokens` (requires all layers loaded).
    pub fn forward_logits(
        &self,
        tokens: &[u32],
        state: &mut BonsaiState,
    ) -> Result<Array2<f32>, String> {
        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or("lm_head not loaded (partial model)")?;
        let h = self.forward_hidden(tokens, state, None, None);
        let hn = rms_norm(&h, &self.final_norm, self.config.rms_norm_eps);
        Ok(lm_head.matmul(&hn))
    }

    /// Final-norm output for `tokens` (for oracle comparison).
    pub fn forward_final_norm(&self, tokens: &[u32], state: &mut BonsaiState) -> Array2<f32> {
        let h = self.forward_hidden(tokens, state, None, None);
        rms_norm(&h, &self.final_norm, self.config.rms_norm_eps)
    }

    fn gdn_forward(
        &self,
        g: &GdnLayer,
        x: &Array2<f32>,
        state: &mut Option<(Array2<f32>, Vec<f32>)>,
        mut trace: Option<&mut Trace>,
    ) -> Array2<f32> {
        let cfg = &self.config;
        let seq = x.nrows();
        let (dk, dv) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        let (hk, hv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();
        let conv_dim = cfg.conv_dim();
        let k_size = cfg.linear_conv_kernel_dim;

        let mut qz = QuantLinear::matmul_many(&[&g.in_proj_qkv, &g.in_proj_z], x);
        let z = qz.pop().unwrap(); // [seq, value_dim]
        let qkv = qz.pop().unwrap(); // [seq, conv_dim]
        let b = g.in_proj_b.matmul(x); // [seq, hv]
        let a = g.in_proj_a.matmul(x); // [seq, hv]
        if let Some(tr) = trace.as_mut() {
            tr.push(("qkv".into(), qkv.clone()));
            tr.push(("z".into(), z.clone()));
            tr.push(("b".into(), b.clone()));
            tr.push(("a".into(), a.clone()));
        }

        let conv_timer = ProfileTimer::new("gdn_conv");
        let (mut conv_state, mut ssm) = state.take().unwrap_or_else(|| {
            (
                Array2::zeros((k_size - 1, conv_dim)),
                vec![0f32; hv * dk * dv],
            )
        });

        // Depthwise causal conv over [conv_state ; qkv], then SiLU.
        let mut conv_in = Array2::zeros((k_size - 1 + seq, conv_dim));
        conv_in
            .slice_mut(ndarray::s![..k_size - 1, ..])
            .assign(&conv_state);
        conv_in
            .slice_mut(ndarray::s![k_size - 1.., ..])
            .assign(&qkv);
        let mut conv_out = Array2::zeros((seq, conv_dim));
        for t in 0..seq {
            for c in 0..conv_dim {
                let mut acc = 0f32;
                for j in 0..k_size {
                    acc += g.conv1d[[c, j]] * conv_in[[t + j, c]];
                }
                conv_out[[t, c]] = silu(acc);
            }
        }
        conv_state.assign(&conv_in.slice(ndarray::s![seq.., ..]));
        if let Some(tr) = trace.as_deref_mut() {
            tr.push(("conv_out".into(), conv_out.clone()));
        }
        drop(conv_timer);
        let recurrence_timer = ProfileTimer::new("gdn_recurrence_and_gate");
        let mut qn_trace = Array2::zeros((seq, key_dim));
        let mut kn_trace = Array2::zeros((seq, key_dim));
        let mut core_raw = Array2::zeros((seq, value_dim));

        let heads_per_k = hv / hk;
        let mut core = Array2::zeros((seq, value_dim));
        let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();
        // l2norm q and k per head, for every token up front (shared by the value heads of
        // a key group). mlx-lm computes this as `rms_norm(x, eps=1e-6) / sqrt(dk)`, i.e.
        // eps is added to the *mean* of squares (HF's l2norm adds it to the sum). The MLX
        // form is the runtime Bonsai ships on, and the two differ measurably at the first
        // token where the conv output is small.
        let mut qn_all = vec![0f32; seq * key_dim];
        let mut kn_all = vec![0f32; seq * key_dim];
        for t in 0..seq {
            let row = conv_out.row(t);
            let row = row.as_slice().unwrap();
            for h in 0..hk {
                for (dst, off) in [(&mut qn_all, 0usize), (&mut kn_all, key_dim)] {
                    let sl = &row[off + h * dk..off + (h + 1) * dk];
                    let inv =
                        1.0 / (sl.iter().map(|v| v * v).sum::<f32>() + dk as f32 * 1e-6).sqrt();
                    for (d, &v) in sl.iter().enumerate() {
                        dst[t * key_dim + h * dk + d] = v * inv;
                    }
                }
            }
            for d in 0..key_dim {
                qn_trace[[t, d]] = qn_all[t * key_dim + d] * inv_sqrt_dk;
                kn_trace[[t, d]] = kn_all[t * key_dim + d];
            }
        }
        // Heads are independent: each runs its own state sequentially over the tokens,
        // heads in parallel. Two passes over S per token: decay fused with kv_mem = Sᵀk,
        // then the rank-1 update fused with out = Sᵀq.
        let mut core_h = vec![0f32; hv * seq * dv];
        let mut raw_h = vec![0f32; hv * seq * dv];
        let (ssm_ptr, core_ptr, raw_ptr) = (
            ssm.as_mut_ptr() as usize,
            core_h.as_mut_ptr() as usize,
            raw_h.as_mut_ptr() as usize,
        );
        pool::global().run(hv, 2, &|h0, h1| {
            let mut delta = vec![0f32; dv];
            let mut out = vec![0f32; dv];
            for h in h0..h1 {
                // SAFETY: heads are claimed exactly once, so these per-head slices are
                // disjoint and the backing vectors outlive the call.
                let (s, core_h, raw_h) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            (ssm_ptr as *mut f32).add(h * dk * dv),
                            dk * dv,
                        ),
                        std::slice::from_raw_parts_mut(
                            (core_ptr as *mut f32).add(h * seq * dv),
                            seq * dv,
                        ),
                        std::slice::from_raw_parts_mut(
                            (raw_ptr as *mut f32).add(h * seq * dv),
                            seq * dv,
                        ),
                    )
                };
                let kh = h / heads_per_k;
                for t in 0..seq {
                    let row = conv_out.row(t);
                    let row = row.as_slice().unwrap();
                    let q = &qn_all[t * key_dim + kh * dk..][..dk];
                    let k = &kn_all[t * key_dim + kh * dk..][..dk];
                    let v = &row[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];
                    let beta = sigmoid(b[[t, h]]);
                    let decay = (-(g.a_log[h].exp()) * softplus(a[[t, h]] + g.dt_bias[h])).exp();
                    // S *= decay; kv_mem[j] = Σ_i S[i][j] k[i]; delta = (v - kv_mem) * beta
                    delta.fill(0.0);
                    for i in 0..dk {
                        let ki = k[i];
                        let srow = &mut s[i * dv..(i + 1) * dv];
                        for j in 0..dv {
                            srow[j] *= decay;
                            delta[j] += srow[j] * ki;
                        }
                    }
                    for j in 0..dv {
                        delta[j] = (v[j] - delta[j]) * beta;
                    }
                    // S[i][j] += k[i] delta[j]; out[j] = Σ_i S[i][j] q[i] / sqrt(dk)
                    out.fill(0.0);
                    for i in 0..dk {
                        let (ki, qi) = (k[i], q[i] * inv_sqrt_dk);
                        let srow = &mut s[i * dv..(i + 1) * dv];
                        for j in 0..dv {
                            srow[j] += ki * delta[j];
                            out[j] += srow[j] * qi;
                        }
                    }
                    raw_h[t * dv..(t + 1) * dv].copy_from_slice(&out);
                    // gated RMSNorm: rms_norm(out) * w * silu(z)
                    let inv = 1.0
                        / (out.iter().map(|v| v * v).sum::<f32>() / dv as f32 + cfg.rms_norm_eps)
                            .sqrt();
                    for j in 0..dv {
                        core_h[t * dv + j] =
                            out[j] * inv * g.norm_weight[j] * silu(z[[t, h * dv + j]]);
                    }
                }
            }
        });
        for h in 0..hv {
            let core_h = &core_h[h * seq * dv..(h + 1) * seq * dv];
            let raw_h = &raw_h[h * seq * dv..(h + 1) * seq * dv];
            for t in 0..seq {
                core.row_mut(t)
                    .slice_mut(ndarray::s![h * dv..(h + 1) * dv])
                    .assign(&ndarray::ArrayView1::from(&core_h[t * dv..(t + 1) * dv]));
                core_raw
                    .row_mut(t)
                    .slice_mut(ndarray::s![h * dv..(h + 1) * dv])
                    .assign(&ndarray::ArrayView1::from(&raw_h[t * dv..(t + 1) * dv]));
            }
        }
        *state = Some((conv_state, ssm));
        if let Some(tr) = trace {
            tr.push(("qn".into(), qn_trace));
            tr.push(("kn".into(), kn_trace));
            tr.push(("core".into(), core_raw));
            tr.push(("gated".into(), core.clone()));
        }
        drop(recurrence_timer);
        g.out_proj.matmul(&core)
    }

    fn attn_forward(
        &self,
        a: &AttnLayer,
        x: &Array2<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        layer_index: usize,
    ) -> Array2<f32> {
        let cfg = &self.config;
        let seq = x.nrows();
        let (nh, nkv, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let rot = cfg.rotary_dim();
        let half = rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / rot as f32))
            .collect();

        let mut qkv = QuantLinear::matmul_many(&[&a.q_proj, &a.k_proj, &a.v_proj], x);
        let v_new = qkv.pop().unwrap();
        let k_raw = qkv.pop().unwrap(); // [seq, nkv * hd]
        let qg = qkv.pop().unwrap(); // [seq, nh * 2hd] = per head [q | gate]

        let attention_timer = ProfileTimer::new("attention_core_and_cache");
        let mut q = Array2::zeros((seq, nh * hd));
        let mut gate = Array2::zeros((seq, nh * hd));
        for t in 0..seq {
            for h in 0..nh {
                let qg_row = qg.row(t);
                let src = &qg_row.as_slice().unwrap()[h * 2 * hd..(h + 1) * 2 * hd];
                let mut head: Vec<f32> = src[..hd].to_vec();
                rms_norm_inplace(&mut head, &a.q_norm, cfg.rms_norm_eps);
                apply_rope(&mut head, pos_offset + t, &inv_freq, half);
                q.row_mut(t).as_slice_mut().unwrap()[h * hd..(h + 1) * hd].copy_from_slice(&head);
                gate.row_mut(t).as_slice_mut().unwrap()[h * hd..(h + 1) * hd]
                    .copy_from_slice(&src[hd..]);
            }
        }
        let mut k_new = Array2::zeros((seq, nkv * hd));
        for t in 0..seq {
            for h in 0..nkv {
                let mut head: Vec<f32> =
                    k_raw.row(t).as_slice().unwrap()[h * hd..(h + 1) * hd].to_vec();
                rms_norm_inplace(&mut head, &a.k_norm, cfg.rms_norm_eps);
                apply_rope(&mut head, pos_offset + t, &inv_freq, half);
                k_new.row_mut(t).as_slice_mut().unwrap()[h * hd..(h + 1) * hd]
                    .copy_from_slice(&head);
            }
        }
        cache.append(&k_new, &v_new);
        let (k, v) = (&*cache, &*cache);
        let kv_len = cache.len;
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nh / nkv;
        let mut out = Array2::zeros((seq, nh * hd));
        // Declarative-attention visibility mask (empty on the parity path).
        let hidden = attention_ctl::hidden_ranges();
        let spans_for = |last: usize| -> Vec<(usize, usize)> {
            if hidden.is_empty() {
                vec![(0, last + 1)]
            } else {
                attention_ctl::visible_spans(&hidden, last)
            }
        };
        // One (head, token) step: causal softmax attention over the cache, then the gate.
        let head_token = |h: usize, t: usize, scores: &mut Vec<f32>, o: &mut [f32]| {
            let kh = h / rep;
            let qpos = pos_offset + t;
            let last = qpos.min(kv_len - 1);
            let q_row = q.row(t);
            let qv = &q_row.as_slice().unwrap()[h * hd..(h + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            let mut attended = 0;
            if !hidden.is_empty() {
                scores[..=last].fill(f32::NEG_INFINITY);
            }
            // Hidden blocks are never read: iterate the visible spans only.
            for &(a, b) in &spans_for(last) {
                attended += b - a;
                for (j, score) in scores[a..b].iter_mut().enumerate() {
                    let kv = &k.key(a + j)[kh * hd..(kh + 1) * hd];
                    let s = qv.iter().zip(kv).map(|(x, y)| x * y).sum::<f32>() * scale;
                    *score = s;
                    max = max.max(s);
                }
            }
            attention_ctl::count(attended, last + 1 - attended);
            // Only causally valid raw scores: masked/future slots would create false repeats.
            repeat_probe::observe(layer_index, h, qpos, &scores[..=last]);
            let mut denom = 0f32;
            for score in scores.iter_mut().take(last + 1) {
                *score = (*score - max).exp();
                denom += *score;
            }
            attention_ctl::observe_mass(layer_index, h, qpos, &scores[..=last], denom);
            let g_row = gate.row(t);
            for (j, &score) in scores.iter().enumerate().take(last + 1) {
                let w = score / denom;
                let vv = &v.value(j)[kh * hd..(kh + 1) * hd];
                for d in 0..hd {
                    o[d] += w * vv[d];
                }
            }
            for d in 0..hd {
                o[d] *= sigmoid(g_row[h * hd + d]);
            }
        };
        if repeat_probe::active() || attention_ctl::mass_active() {
            // The probes collect on the calling thread: stay serial.
            let mut scores = vec![0f32; kv_len];
            for h in 0..nh {
                for t in 0..seq {
                    let mut o = out.row_mut(t);
                    let o = &mut o.as_slice_mut().unwrap()[h * hd..(h + 1) * hd];
                    head_token(h, t, &mut scores, o);
                }
            }
        } else {
            let out_ptr = out.as_mut_ptr() as usize;
            let row_stride = nh * hd;
            pool::global().run(nh, 1, &|h0, h1| {
                let mut scores = vec![0f32; kv_len];
                for h in h0..h1 {
                    for t in 0..seq {
                        // SAFETY: each head's slice of every output row is claimed once,
                        // so the slices are disjoint and `out` outlives the call.
                        let o = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add(t * row_stride + h * hd),
                                hd,
                            )
                        };
                        head_token(h, t, &mut scores, o);
                    }
                }
            });
        }
        drop(attention_timer);
        a.o_proj.matmul(&out)
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

fn rms_norm(x: &Array2<f32>, w: &[f32], eps: f32) -> Array2<f32> {
    let _timer = ProfileTimer::new("rms_norm");
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        rms_norm_inplace(row.as_slice_mut().unwrap(), w, eps);
    }
    out
}

fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    for (v, &wi) in x.iter_mut().zip(w) {
        *v = *v * inv * wi;
    }
}

/// Rotate-half RoPE on the first `2 * half` dims of `head`.
fn apply_rope(head: &mut [f32], pos: usize, inv_freq: &[f32], half: usize) {
    for i in 0..half {
        let ang = pos as f32 * inv_freq[i];
        let (s, c) = ang.sin_cos();
        let (x1, x2) = (head[i], head[i + half]);
        head[i] = x1 * c - x2 * s;
        head[i + half] = x2 * c + x1 * s;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn packed_loader_matches_affine_reference() {
        use crate::mlx_quant::pack_codes;
        for bits in [1, 2] {
            for pattern in 0..4 {
                let (rows, cols, group) = (3, 256, 128);
                let codes = Array2::from_shape_fn((rows, cols), |(r, c)| match pattern {
                    0 => ((r * 31 + c * 17 + c / 7) % (bits as usize + 1)) as u8,
                    1 => 0,
                    2 => 1,
                    _ => bits as u8,
                });
                let scales =
                    Array2::from_shape_fn((rows, cols / group), |(r, g)| (r + g) as f32 * 0.25);
                let biases = scales.mapv(|s| if bits == 1 { -s * 0.5 } else { -s });
                let t = MlxQuantTensor {
                    codes,
                    scales,
                    biases,
                    bits,
                    group_size: group,
                };
                let bytes: Vec<u8> = pack_codes(&t.codes, bits)
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let q = QuantLinear::from_packed(
                    bytes,
                    rows,
                    cols,
                    MlxQuantConfig {
                        bits,
                        group_size: group,
                    },
                    t.scales.iter().copied().collect(),
                    t.biases.as_slice().unwrap(),
                )
                .unwrap();
                let dense = t.dequantize();
                for r in 0..rows {
                    assert_eq!(q.row(r), dense.row(r).to_vec());
                }
                if pattern == 0 {
                    let old = QuantLinear::from_mlx(&t);
                    let x = Array2::from_shape_fn((1, cols), |(_, c)| (c % 13) as f32 - 6.0);
                    assert_eq!(q.matmul(&x), old.matmul(&x));
                }
            }
        }
    }

    #[test]
    fn packed_loader_rejects_invalid_encodings() {
        let cfg = MlxQuantConfig {
            bits: 2,
            group_size: 64,
        };
        let bytes = vec![0u8; 16];
        let load = |bytes: &[u8], cols, cfg, scales, biases: &[f32]| {
            QuantLinear::from_packed(bytes.to_vec(), 1, cols, cfg, scales, biases).is_err()
        };
        assert!(load(&[255; 16], 64, cfg, vec![1.0], &[-1.0]));
        assert!(load(&bytes[..15], 64, cfg, vec![1.0], &[-1.0]));
        assert!(load(&bytes, 64, cfg, vec![1.0], &[1.0]));
        assert!(load(&bytes, 64, cfg, vec![-1.0], &[1.0]));
        assert!(load(&bytes, 64, cfg, vec![f32::NAN], &[-1.0]));
        assert!(load(&bytes, 64, cfg, vec![1.0], &[]));
        assert!(load(&bytes, 32, cfg, vec![1.0], &[-1.0]));
        for cfg in [
            MlxQuantConfig {
                bits: 0,
                group_size: 64,
            },
            MlxQuantConfig {
                bits: 2,
                group_size: 0,
            },
        ] {
            assert!(load(&bytes, 64, cfg, vec![1.0], &[-1.0]));
        }
    }

    #[test]
    fn cached_loader_reads_safetensors_and_checks_shapes() {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let header = serde_json::json!({
            "q.weight": { "dtype": "U32", "shape": [1, 4], "data_offsets": [0, 16] },
            "q.scales": { "dtype": "F32", "shape": [1, 1], "data_offsets": [16, 20] },
            "q.biases": { "dtype": "F32", "shape": [1, 1], "data_offsets": [20, 24] }
        })
        .to_string();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&[0x24; 16]).unwrap();
        file.write_all(&1.0f32.to_le_bytes()).unwrap();
        file.write_all(&(-1.0f32).to_le_bytes()).unwrap();
        let mut loader = BonsaiLoader::open(file.path()).unwrap();
        let cfg = MlxQuantConfig {
            bits: 2,
            group_size: 64,
        };
        let old = crate::mlx_quant::load_quantized(file.path(), "q", cfg).unwrap();
        assert_eq!(
            loader.quantized("q", cfg, None).unwrap().row(0),
            old.dequantize().row(0).to_vec()
        );
        assert_eq!(
            loader.quantized("q", cfg, None).unwrap().row(0),
            old.dequantize().row(0).to_vec()
        );
        assert!(loader.quantized("missing", cfg, None).is_err());
        loader.header.get_mut("q.biases").unwrap().shape = vec![1, 2];
        assert!(matches!(
            loader.quantized("q", cfg, None),
            Err(LoadError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn packed_loader_preserves_underflow_group_rounding() {
        let codes = Array2::from_shape_fn((1, 128), |(_, c)| (c % 3) as u8);
        let t = MlxQuantTensor {
            codes,
            scales: ndarray::array![[1.1920929e-7, 0.25]],
            biases: ndarray::array![[-5.9604645e-8, -0.25]],
            bits: 2,
            group_size: 64,
        };
        let bytes: Vec<u8> = crate::mlx_quant::pack_codes(&t.codes, 2)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let q = QuantLinear::from_packed(
            bytes,
            1,
            128,
            MlxQuantConfig {
                bits: 2,
                group_size: 64,
            },
            t.scales.iter().copied().collect(),
            t.biases.as_slice().unwrap(),
        )
        .unwrap();
        let old = QuantLinear::from_mlx(&t);
        assert_eq!(q.row(0), old.row(0));
        assert_eq!(q.scales, old.scales);
    }

    fn quant_from_values(vals: &Array2<i8>, group: usize, ternary: bool) -> QuantLinear {
        let (rows, cols) = vals.dim();
        let codes = vals.mapv(|v| {
            if ternary {
                (v + 1) as u8
            } else {
                (v > 0) as u8
            }
        });
        let groups = cols / group;
        let s_g = |r: usize, g: usize| 1.0 + 0.5 * (r + g) as f32;
        let scales = Array2::from_shape_fn((rows, groups), |(r, g)| {
            if ternary {
                s_g(r, g)
            } else {
                2.0 * s_g(r, g)
            }
        });
        let biases = Array2::from_shape_fn((rows, groups), |(r, g)| -s_g(r, g));
        let t = MlxQuantTensor {
            codes,
            scales,
            biases,
            bits: if ternary { 2 } else { 1 },
            group_size: group,
        };
        QuantLinear::from_mlx(&t)
    }

    #[test]
    fn row_dot_matches_scalar_reference() {
        for ternary in [false, true] {
            let (rows, cols, group) = (3, 512, 128);
            let vals = Array2::from_shape_fn((rows, cols), |(r, c)| {
                let v = ((r * 131 + c * 7919 + c / 3) % 3) as i8 - 1;
                if ternary || v != 0 {
                    v
                } else {
                    1
                }
            });
            let q = quant_from_values(&vals, group, ternary);
            let x = Array2::from_shape_fn((5, cols), |(s, c)| {
                ((c * 37 + s * 11) % 23) as f32 * 0.1 - 1.1
            });
            let y = q.matmul(&x);
            for s in 0..5 {
                let xr = x.row(s).to_vec();
                for r in 0..rows {
                    let expect = q.row_dot_reference(r, &xr);
                    let got = y[[s, r]];
                    assert!(
                        (got - expect).abs() <= 1e-4 * expect.abs().max(1.0),
                        "ternary={ternary} s={s} r={r}: {got} vs {expect}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn int8_matmul_tracks_f32() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for ternary in [false, true] {
            let (rows, cols, group) = (4, 512, 128);
            let vals = Array2::from_shape_fn((rows, cols), |(r, c)| {
                let v = ((r * 131 + c * 7919 + c / 3) % 3) as i8 - 1;
                if ternary || v != 0 {
                    v
                } else {
                    1
                }
            });
            let q = quant_from_values(&vals, group, ternary);
            let x = Array2::from_shape_fn((5, cols), |(s, c)| {
                ((c * 37 + s * 11) % 23) as f32 * 0.1 - 1.1
            });
            let y = q.matmul(&x);
            let y8 = q.matmul_i8(x.as_slice().unwrap(), 5);
            let (mut err, mut norm) = (0f32, 0f32);
            for (a, b) in y.iter().zip(y8.iter()) {
                err += (a - b).powi(2);
                norm += a * a;
            }
            let rel = (err / norm).sqrt();
            assert!(rel < 2e-2, "ternary={ternary}: int8 drift {rel}");
        }
    }

    /// The int8 kernel must equal an exact integer reference (same quantised x, same
    /// group scale product) up to f32 summation order: catches any code-expansion or
    /// lane-permutation slip that the loose drift bound would hide.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn int8_matmul_matches_integer_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for ternary in [false, true] {
            let (rows, cols, group) = (3, 512, 128);
            let vals = Array2::from_shape_fn((rows, cols), |(r, c)| {
                let h = (r * 1000003 + c * 7919) % 97;
                let v = (h % 3) as i8 - 1;
                if ternary || v != 0 {
                    v
                } else {
                    1
                }
            });
            let q = quant_from_values(&vals, group, ternary);
            let seq = 5;
            let x = Array2::from_shape_fn((seq, cols), |(s, c)| {
                (((c * 37 + s * 11) % 23) as f32 * 0.1 - 1.1) * (1.0 + (c % 5) as f32)
            });
            let y8 = q.matmul_i8(x.as_slice().unwrap(), seq);
            for s in 0..seq {
                for r in 0..rows {
                    let mut expect = 0f64;
                    for g in 0..cols / group {
                        let xg = &x.as_slice().unwrap()[s * cols + g * group..][..group];
                        let m = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                        let mut isum = 0i64;
                        for (c, v) in xg.iter().enumerate() {
                            let t = vals[[r, g * group + c]] as i64;
                            isum += t * (v * inv).round() as i64;
                        }
                        let w_scale = q.scales[r * (cols / group) + g];
                        expect += isum as f64 * (w_scale * (m / 127.0)) as f64;
                    }
                    let got = y8[[s, r]] as f64;
                    assert!(
                        (got - expect).abs() <= 1e-5 * expect.abs().max(1.0),
                        "ternary={ternary} s={s} r={r}: {got} vs {expect}"
                    );
                }
            }
        }
    }

    #[test]
    fn quant_linear_matches_dense_reference() {
        for ternary in [false, true] {
            let (rows, cols, group) = (5, 256, 128);
            let vals = Array2::from_shape_fn((rows, cols), |(r, c)| {
                let v = ((r * 31 + c * 7) % 3) as i8 - 1;
                if ternary {
                    v
                } else if v >= 0 {
                    1
                } else {
                    -1
                }
            });
            let ql = quant_from_values(&vals, group, ternary);
            let x = Array2::from_shape_fn((3, cols), |(t, c)| {
                ((t + 1) as f32) * (c as f32 * 0.01 - 1.0)
            });
            let y = ql.matmul(&x);
            for t in 0..3 {
                for r in 0..rows {
                    let mut expect = 0f32;
                    for c in 0..cols {
                        let s = 1.0 + 0.5 * (r + c / group) as f32;
                        expect += x[[t, c]] * s * vals[[r, c]] as f32;
                    }
                    assert!(
                        (y[[t, r]] - expect).abs() < 1e-3,
                        "ternary={ternary} t={t} r={r} got {} want {expect}",
                        y[[t, r]]
                    );
                }
            }
            let row0 = ql.row(0);
            for c in 0..cols {
                let s = 1.0 + 0.5 * (c / group) as f32;
                assert_eq!(row0[c], s * vals[[0, c]] as f32);
            }
        }
    }

    #[test]
    fn rope_rotates_pairs_i_and_i_plus_half() {
        let mut h = vec![1.0, 0.0, 0.0, 0.0, 9.0, 9.0]; // rot dims 4, pass-through 2
        apply_rope(&mut h, 1, &[std::f32::consts::FRAC_PI_2, 0.0], 2);
        assert!((h[0]).abs() < 1e-6 && (h[2] - 1.0).abs() < 1e-6);
        assert_eq!(&h[4..], &[9.0, 9.0]);
    }
    #[test]
    fn hadamard_rotation_matches_reference_and_inverts() {
        // H4 (Sylvester) / 2 applied to signs ⊙ x, checked against the explicit matrix.
        let h = Hadamard {
            block: 4,
            signs: vec![1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
        };
        let x = [0.5f32, -1.25, 2.0, 0.75, 3.0, -0.5, 1.5, -2.0];
        let y = h.forward_rows(&x);
        let h4 = [
            [1., 1., 1., 1.],
            [1., -1., 1., -1.],
            [1., 1., -1., -1.],
            [1., -1., -1., 1.],
        ];
        for b in 0..2 {
            for i in 0..4 {
                let want: f32 = (0..4)
                    .map(|j| h4[i][j] * h.signs[b * 4 + j] * x[b * 4 + j])
                    .sum::<f32>()
                    / 2.0;
                assert!((y[b * 4 + i] - want).abs() < 1e-6);
            }
        }
        // Block 16 exercises the unrolled 8-point stage: H[i][j] = (-1)^popcount(i & j) / 4.
        let h16 = Hadamard {
            block: 16,
            signs: vec![1.0; 16],
        };
        let x16: Vec<f32> = (0..16u32).map(|i| (i as f32 * 0.37).sin()).collect();
        let y16 = h16.forward_rows(&x16);
        for (i, &got) in y16.iter().enumerate() {
            let want: f32 = (0..16usize)
                .map(|j| {
                    if (i & j).count_ones() % 2 == 0 {
                        x16[j]
                    } else {
                        -x16[j]
                    }
                })
                .sum::<f32>()
                / 4.0;
            assert!((got - want).abs() < 1e-5, "{i}: {got} vs {want}");
        }
        let mut back = y.clone();
        h.inverse_row(&mut back);
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-6);
        }
        // A rotated QuantLinear multiplies by the rotated activations.
        let rows = 3;
        let cols = 128;
        let sign: Vec<u64> = (0..rows * 2)
            .map(|i| 0x9E37_79B9_7F4A_7C15u64.rotate_left(i as u32))
            .collect();
        let nz: Vec<u64> = (0..rows * 2)
            .map(|i| !(0x0F0F_F0F0u64 << (i % 7)))
            .collect();
        let base = QuantLinear::from_planes(rows, cols, 64, sign, Some(nz), vec![0.5; rows * 2]);
        let mut q = QuantLinear::from_codes(
            rows,
            cols,
            64,
            true,
            base.codes().to_vec(),
            base.scales().to_vec(),
        );
        let signs: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        q.set_hadamard(32, signs.clone()).unwrap();
        assert!(q.set_hadamard(48, signs.clone()).is_err());
        let x = Array2::from_shape_fn((2, cols), |(s, c)| {
            (s as f32 + 1.0) * ((c * 7 % 11) as f32 - 5.0)
        });
        let want = base.matmul(
            &Array2::from_shape_vec(
                (2, cols),
                q.hadamard().unwrap().forward_rows(x.as_slice().unwrap()),
            )
            .unwrap(),
        );
        let got = q.matmul(&x);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{a} vs {b}");
        }
    }
}
