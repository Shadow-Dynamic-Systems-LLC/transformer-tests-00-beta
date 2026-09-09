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

pub mod repeat_probe;

use ndarray::{Array2, Axis};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Process-wide: quantise activations to int8 (per 128-group absmax) inside
/// `QuantLinear::matmul` and use the `vdotq_s32` kernel. Off = exact f32 path.
static INT8_ACTIVATIONS: AtomicBool = AtomicBool::new(false);

pub fn set_int8_activations(on: bool) {
    INT8_ACTIVATIONS.store(on, Ordering::Relaxed);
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

/// Weight matrix `[rows, cols]` with values `s[r, c/group] * t[r, c]`,
/// `t ∈ {-1, 0, +1}`, stored as bit-planes: `sign` (1 = positive) and
/// `nonzero` (absent for binary).
pub struct QuantLinear {
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    words_per_row: usize,
    sign: Vec<u64>,
    nonzero: Option<Vec<u64>>,
    /// `[rows * groups]`
    scales: Vec<f32>,
}

impl QuantLinear {
    /// Consume MLX bytes directly, preserving legacy rounding for exceptional affine groups.
    fn from_packed(
        packed: &[u8],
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
            || cols == 0
            || !cols.is_multiple_of(group)
            || rows == 0
        {
            return Err(invalid(
                "requires bits 1/2 and columns divisible by a positive 64-aligned group",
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
        let mut sign = vec![0u64; count / 64];
        let mut nonzero = if ternary {
            let mut nz = vec![0u64; sign.len()];
            sign.par_iter_mut()
                .zip(nz.par_iter_mut())
                .zip(packed.par_chunks_exact(16))
                .try_for_each(|((sign, nz), bytes)| -> Result<(), LoadError> {
                    let mut positive = 0u64;
                    let mut zero = 0u64;
                    for (i, bytes) in bytes.chunks_exact(8).enumerate() {
                        let word = u64::from_le_bytes(bytes.try_into().unwrap());
                        let low = compact_even_bits(word);
                        let high = compact_even_bits(word >> 1);
                        if low & high != 0 {
                            return Err(invalid("reserved ternary code 3"));
                        }
                        positive |= (high as u64) << (32 * i);
                        zero |= (low as u64) << (32 * i);
                    }
                    *sign = positive;
                    *nz = !zero;
                    Ok(())
                })?;
            Some(nz)
        } else {
            sign.par_iter_mut()
                .zip(packed.par_chunks_exact(8))
                .for_each(|(sign, bytes)| {
                    *sign = u64::from_le_bytes(bytes.try_into().unwrap());
                });
            None
        };
        if !exceptional.is_empty() {
            // A float16-underflow embedding row in the shipped ternary pack is not
            // symmetric. Match from_mlx's tensor-wide max code and group rounding.
            let max_code = if sign.iter().any(|&s| s != 0) {
                cfg.bits as f32
            } else if nonzero
                .as_ref()
                .is_some_and(|nz| nz.iter().any(|&n| n != u64::MAX))
            {
                1.0
            } else {
                0.0
            };
            let per_byte = 8 / cfg.bits as usize;
            let mask = (1u8 << cfg.bits) - 1;
            for (index, scale, bias) in exceptional {
                let s_g = bias.abs().max((scale * max_code + bias).abs());
                scales[index] = s_g;
                for c in index * group..(index + 1) * group {
                    let code = (packed[c / per_byte] >> (c % per_byte * cfg.bits as usize)) & mask;
                    let val = ((scale * code as f32 + bias) / s_g.max(1e-30)).round() as i32;
                    let bit = 1u64 << (c % 64);
                    sign[c / 64] = (sign[c / 64] & !bit) | if val > 0 { bit } else { 0 };
                    if let Some(nz) = &mut nonzero {
                        nz[c / 64] = (nz[c / 64] & !bit) | if val != 0 { bit } else { 0 };
                    }
                }
            }
        }
        Ok(Self::from_planes(rows, cols, group, sign, nonzero, scales))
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
    /// for binary). `scales` is `[rows * (cols / group)]`.
    pub fn from_planes(
        rows: usize,
        cols: usize,
        group: usize,
        sign: Vec<u64>,
        nonzero: Option<Vec<u64>>,
        scales: Vec<f32>,
    ) -> Self {
        assert_eq!(cols % 64, 0, "cols must be a multiple of 64");
        assert_eq!(group % 64, 0, "group must be a multiple of 64");
        let words_per_row = cols / 64;
        assert_eq!(sign.len(), rows * words_per_row);
        if let Some(nz) = &nonzero {
            assert_eq!(nz.len(), rows * words_per_row);
        }
        assert_eq!(scales.len(), rows * (cols / group));
        Self {
            rows,
            cols,
            group,
            words_per_row,
            sign,
            nonzero,
            scales,
        }
    }

    fn groups(&self) -> usize {
        self.cols / self.group
    }

    /// Dequantised row `r` (used for the embedding table).
    pub fn row(&self, r: usize) -> Vec<f32> {
        let groups = self.groups();
        let mut out = vec![0f32; self.cols];
        for (c, o) in out.iter_mut().enumerate() {
            let idx = r * self.words_per_row + c / 64;
            let bit = 1u64 << (c % 64);
            let nz = self.nonzero.as_ref().is_none_or(|nz| nz[idx] & bit != 0);
            if nz {
                let s = self.scales[r * groups + c / self.group];
                *o = if self.sign[idx] & bit != 0 { s } else { -s };
            }
        }
        out
    }

    /// `y[t, r] = Σ_c W[r, c] x[t, c]` for `x: [seq, cols]`.
    pub fn matmul(&self, x: &Array2<f32>) -> Array2<f32> {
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
            ys.par_chunks_mut(seq)
                .enumerate()
                .with_min_len(4)
                .for_each(|(r, o)| f(r, o));
        }
        let out = if seq == 1 {
            ys
        } else {
            (0..seq * self.rows)
                .map(|i| ys[(i % self.rows) * seq + i / self.rows])
                .collect()
        };
        Array2::from_shape_vec((seq, self.rows), out).unwrap()
    }

    /// int8-activation matmul: per-group absmax quantisation of `x`, lanes permuted to
    /// the order `neon::row_dot_i8` expands weight bits in. Public for drift tests.
    #[cfg(target_arch = "aarch64")]
    pub fn matmul_i8(&self, xs: &[f32], seq: usize) -> Array2<f32> {
        let prep_timer = ProfileTimer::new("activation_i8_subset");
        let (cols, group, groups) = (self.cols, self.group, self.groups());
        // Lane j of 16-lane chunk k holds byte (j & 7), bit 2k + (j >> 3) of the word.
        let perm: [usize; 64] =
            std::array::from_fn(|l| (l % 8 / 2) * 16 + ((l / 8) | ((l & 1) << 3)));
        let mut x8 = vec![0i8; seq * cols];
        let mut xsc = vec![0f32; seq * groups];
        for s in 0..seq {
            for g in 0..groups {
                let src = &xs[s * cols + g * group..s * cols + (g + 1) * group];
                let m = src.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
                xsc[s * groups + g] = m / 127.0;
                for (w, word) in src.chunks_exact(64).enumerate() {
                    let dst = &mut x8[s * cols + g * group + w * 64..][..64];
                    for (l, v) in word.iter().enumerate() {
                        dst[perm[l]] = (v * inv).round() as i8;
                    }
                }
            }
        }
        drop(prep_timer);
        let wpr = self.words_per_row;
        self.rows_par(seq, |r, out| {
            let sign = &self.sign[r * wpr..(r + 1) * wpr];
            let nz = self.nonzero.as_ref().map(|nz| &nz[r * wpr..(r + 1) * wpr]);
            let scales = &self.scales[r * groups..(r + 1) * groups];
            let wpg = group / 64;
            // SAFETY: dotprod checked by the caller; slice lengths consistent by construction.
            let mut s0 = 0;
            while s0 < out.len() {
                let n = (out.len() - s0).min(4);
                let x8 = &x8[s0 * cols..(s0 + n) * cols];
                let xsc = &xsc[s0 * groups..(s0 + n) * groups];
                let o = &mut out[s0..s0 + n];
                unsafe {
                    block_dispatch!(row_dot_i8, nz, n, sign, scales, x8, xsc, wpg, cols, groups, o);
                }
                s0 += n;
            }
        })
    }

    /// `out[s] = Σ_c W[r, c] x[s, c]` for every token `s`; `xneg` must equal `-x`.
    fn row_dot(&self, r: usize, x: &[f32], xneg: &[f32], out: &mut [f32]) {
        let groups = self.groups();
        let w0 = r * self.words_per_row;
        let sign = &self.sign[w0..w0 + self.words_per_row];
        let nz = self
            .nonzero
            .as_ref()
            .map(|nz| &nz[w0..w0 + self.words_per_row]);
        let scales = &self.scales[r * groups..(r + 1) * groups];
        let wpg = self.group / 64;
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
                    block_dispatch!(row_dot, nz, n, sign, scales, xs, xn, wpg, cols, o);
                }
                s0 += n;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = xneg;
            for (s, o) in out.iter_mut().enumerate() {
                *o = row_dot_scalar(sign, nz, scales, &x[s * cols..(s + 1) * cols], wpg);
            }
        }
    }
}

/// Call `neon::$k::<TERNARY, N>(sign, nz_or_sign, ...)` for the runtime block size `n ∈ 1..=4`.
#[cfg(target_arch = "aarch64")]
macro_rules! block_dispatch {
    ($k:ident, $nz:expr, $n:expr, $sign:expr, $($a:expr),*) => {
        match ($nz, $n) {
            (Some(nz), 1) => neon::$k::<true, 1>($sign, nz, $($a),*),
            (Some(nz), 2) => neon::$k::<true, 2>($sign, nz, $($a),*),
            (Some(nz), 3) => neon::$k::<true, 3>($sign, nz, $($a),*),
            (Some(nz), _) => neon::$k::<true, 4>($sign, nz, $($a),*),
            (None, 1) => neon::$k::<false, 1>($sign, $sign, $($a),*),
            (None, 2) => neon::$k::<false, 2>($sign, $sign, $($a),*),
            (None, 3) => neon::$k::<false, 3>($sign, $sign, $($a),*),
            (None, _) => neon::$k::<false, 4>($sign, $sign, $($a),*),
        }
    };
}
#[cfg(target_arch = "aarch64")]
use block_dispatch;

/// Portable reference: walk set bits of `pos = sign & nz` / `neg = !sign & nz`.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn row_dot_scalar(sign: &[u64], nz: Option<&[u64]>, scales: &[f32], x: &[f32], wpg: usize) -> f32 {
    let mut acc = 0f32;
    for (g, &scale) in scales.iter().enumerate() {
        let mut gacc = 0f32;
        for w in g * wpg..(g + 1) * wpg {
            let s = sign[w];
            let n = nz.map_or(u64::MAX, |nz| nz[w]);
            let xw = &x[w * 64..(w + 1) * 64];
            let mut pos = s & n;
            let mut neg = !s & n;
            while pos != 0 {
                gacc += xw[pos.trailing_zeros() as usize];
                pos &= pos - 1;
            }
            while neg != 0 {
                gacc -= xw[neg.trailing_zeros() as usize];
                neg &= neg - 1;
            }
        }
        acc += gacc * scale;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
mod neon {
    // Kernels index const-size register arrays by loop counter on purpose (full unroll).
    #![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    use std::arch::aarch64::*;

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

    /// One packed row against `N ≤ 4` token rows of `x` (`x`/`xneg`: `N * cols` floats,
    /// `out`: `N`). Bits become lane masks via `cmtst` once per 4 lanes and are shared by
    /// all `N` tokens; per token the sign picks `x`/`xneg` with one `vbsl` and `nz` zeroes
    /// with `vand`, then `fadd`. Ternary: 5 ALU ops per 4 lanes at N=1, ~3.5 at N=4.
    /// `4 / N` accumulators per token hide add latency (N tokens already interleave).
    /// Summation order differs from the scalar path (lane-wise, not bit order).
    ///
    /// # Safety
    /// `sign`/`nz` hold `scales.len() * wpg` words and `x`/`xneg` `N * cols` floats with
    /// `cols >= 64 * words`.
    #[target_feature(enable = "neon")]
    pub unsafe fn row_dot<const TERNARY: bool, const N: usize>(
        sign: &[u64],
        nz: &[u64],
        scales: &[f32],
        x: &[f32],
        xneg: &[f32],
        wpg: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        const { assert!(N >= 1 && N <= 4) };
        let words = scales.len() * wpg;
        debug_assert!(sign.len() >= words && nz.len() >= words && cols >= words * 64);
        debug_assert!(x.len() >= N * cols && xneg.len() >= N * cols && out.len() >= N);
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
                // Zero lanes have sign 0, so `neg` is set there too; `nz` masks them.
                let neg = !*sign.get_unchecked(w);
                let nzw = if TERNARY {
                    *nz.get_unchecked(w)
                } else {
                    u64::MAX
                };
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

    #[inline(always)]
    unsafe fn cmtst8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        let r: uint8x16_t;
        std::arch::asm!(
            "cmtst {r:v}.16b, {a:v}.16b, {b:v}.16b",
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

    /// int8 variant for `N ≤ 4` tokens: `x8` holds `N` permuted int8 activation rows
    /// (`N * cols`), `xs` their per-group scales (`N * groups`). Each 64-bit word is
    /// broadcast and expanded once — chunk k (16 lanes) tests bit `2k + (j >> 3)` of byte
    /// `j & 7`, `t = cmtst(neg) − cmtst(pos)` ∈ {-1, 0, 1} (binary: `cmtst(neg) | 1`) — then
    /// one `sdot` per token per chunk. ~4.5 ops per 16 weights at N=1, ~1.9 at N=4.
    ///
    /// # Safety
    /// `sign`/`nz` hold `scales.len() * wpg` words, `x8` `N * cols` bytes with
    /// `cols >= 64 * words`, `xs` `N * groups` scales; caller checked the `dotprod` feature.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn row_dot_i8<const TERNARY: bool, const N: usize>(
        sign: &[u64],
        nz: &[u64],
        scales: &[f32],
        x8: &[i8],
        xs: &[f32],
        wpg: usize,
        cols: usize,
        groups: usize,
        out: &mut [f32],
    ) {
        const { assert!(N >= 1 && N <= 4) };
        let words = scales.len() * wpg;
        debug_assert!(sign.len() >= words && nz.len() >= words && cols >= words * 64);
        debug_assert!(x8.len() >= N * cols && xs.len() >= N * groups && out.len() >= N);
        let a = 4 / N;
        let sel: [uint8x16_t; 4] = std::array::from_fn(|k| {
            let m: [u8; 16] = std::array::from_fn(|j| 1 << (2 * k + (j >> 3)));
            vld1q_u8(m.as_ptr())
        });
        let ones = vdupq_n_s8(1);
        let zero = vdupq_n_s32(0);
        let mut tot = [vdupq_n_f32(0.0); N];
        for (g, &scale) in scales.iter().enumerate() {
            let mut acc = [[zero; 4]; N];
            for w in g * wpg..(g + 1) * wpg {
                let s = *sign.get_unchecked(w);
                let n = if TERNARY {
                    *nz.get_unchecked(w)
                } else {
                    u64::MAX
                };
                let negd = vreinterpretq_u8_u64(vdupq_n_u64(!s & n));
                let posd = vreinterpretq_u8_u64(vdupq_n_u64(s & n));
                let t: [int8x16_t; 4] = std::array::from_fn(|k| {
                    let nm = vreinterpretq_s8_u8(cmtst8(negd, sel[k]));
                    if TERNARY {
                        vsubq_s8(nm, vreinterpretq_s8_u8(cmtst8(posd, sel[k])))
                    } else {
                        vorrq_s8(nm, ones)
                    }
                });
                for j in 0..N {
                    let xp = x8.as_ptr().add(j * cols + w * 64);
                    for k in 0..4 {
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

pub struct GdnLayer {
    pub in_proj_qkv: QuantLinear,
    pub in_proj_z: QuantLinear,
    pub in_proj_b: QuantLinear,
    pub in_proj_a: QuantLinear,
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

/// Per-layer recurrent / cache state for incremental decoding.
/// Named intermediate activations (first layer only), for parity debugging.
pub type Trace = Vec<(String, Array2<f32>)>;

pub struct BonsaiState {
    /// GDN: last `kernel-1` conv inputs `[kernel-1, conv_dim]` and SSM state
    /// `[num_v_heads, dk, dv]` (flattened).
    gdn: Vec<Option<(Array2<f32>, Vec<f32>)>>,
    /// Attention: cached post-norm, post-RoPE K and V `[t, n_kv * head_dim]`.
    kv: Vec<Option<(Array2<f32>, Array2<f32>)>>,
    pub pos: usize,
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

fn compact_even_bits(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | x >> 1) & 0x3333_3333_3333_3333;
    x = (x | x >> 2) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | x >> 4) & 0x00ff_00ff_00ff_00ff;
    x = (x | x >> 8) & 0x0000_ffff_0000_ffff;
    (x | x >> 16) as u32
}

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

    fn quantized(&self, base: &str, cfg: MlxQuantConfig) -> Result<QuantLinear, LoadError> {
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
        QuantLinear::from_packed(
            &self.bytes(w)?,
            rows,
            cols,
            cfg,
            self.floats(s)?,
            &self.floats(b)?,
        )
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
        let ql = |name: &str| -> Result<QuantLinear, LoadError> { file.quantized(name, q) };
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
                    in_proj_b: ql(&format!("{p}.linear_attn.in_proj_b"))?,
                    in_proj_a: ql(&format!("{p}.linear_attn.in_proj_a"))?,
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
            kv: (0..self.layers.len()).map(|_| None).collect(),
            pos: 0,
        }
    }

    // -----------------------------------------------------------------------
    // Forward
    // -----------------------------------------------------------------------

    pub fn embed(&self, tokens: &[u32]) -> Array2<f32> {
        let mut h = Array2::zeros((tokens.len(), self.config.hidden_size));
        for (i, &t) in tokens.iter().enumerate() {
            h.row_mut(i).assign(&ndarray::Array1::from_vec(
                self.embed_tokens.row(t as usize),
            ));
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
            let mut gate = layer.gate_proj.matmul(&normed);
            let elementwise_timer = ProfileTimer::new("mlp_elementwise");
            gate.mapv_inplace(silu);
            drop(elementwise_timer);
            let up = layer.up_proj.matmul(&normed);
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

        let qkv = g.in_proj_qkv.matmul(x); // [seq, conv_dim]
        let z = g.in_proj_z.matmul(x); // [seq, value_dim]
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
        let mut qn = vec![0f32; key_dim];
        let mut kn = vec![0f32; key_dim];
        let mut delta = vec![0f32; dv];
        let mut out = vec![0f32; dv];
        for t in 0..seq {
            let row = conv_out.row(t);
            let row = row.as_slice().unwrap();
            // l2norm q and k per head. mlx-lm computes this as
            // `rms_norm(x, eps=1e-6) / sqrt(dk)`, i.e. eps is added to the
            // *mean* of squares (HF's l2norm adds it to the sum). The MLX form is
            // the runtime Bonsai ships on, and the two differ measurably at the
            // first token where the conv output is small.
            for h in 0..hk {
                for (dst, off) in [(&mut qn, 0usize), (&mut kn, key_dim)] {
                    let sl = &row[off + h * dk..off + (h + 1) * dk];
                    let inv =
                        1.0 / (sl.iter().map(|v| v * v).sum::<f32>() + dk as f32 * 1e-6).sqrt();
                    for (d, &v) in sl.iter().enumerate() {
                        dst[h * dk + d] = v * inv;
                    }
                }
            }
            for d in 0..key_dim {
                qn_trace[[t, d]] = qn[d] * inv_sqrt_dk;
                kn_trace[[t, d]] = kn[d];
            }
            for h in 0..hv {
                let kh = h / heads_per_k;
                let q = &qn[kh * dk..(kh + 1) * dk];
                let k = &kn[kh * dk..(kh + 1) * dk];
                let v = &row[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];
                let beta = sigmoid(b[[t, h]]);
                let decay = (-(g.a_log[h].exp()) * softplus(a[[t, h]] + g.dt_bias[h])).exp();
                let s = &mut ssm[h * dk * dv..(h + 1) * dk * dv]; // [dk][dv]
                for val in s.iter_mut() {
                    *val *= decay;
                }
                // kv_mem[j] = Σ_i S[i][j] k[i]; delta = (v - kv_mem) * beta
                delta.fill(0.0);
                for i in 0..dk {
                    let ki = k[i];
                    let srow = &s[i * dv..(i + 1) * dv];
                    for j in 0..dv {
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
                for j in 0..dv {
                    core_raw[[t, h * dv + j]] = out[j];
                }
                // gated RMSNorm: rms_norm(out) * w * silu(z)
                let inv = 1.0
                    / (out.iter().map(|v| v * v).sum::<f32>() / dv as f32 + cfg.rms_norm_eps)
                        .sqrt();
                for j in 0..dv {
                    core[[t, h * dv + j]] =
                        out[j] * inv * g.norm_weight[j] * silu(z[[t, h * dv + j]]);
                }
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
        cache: &mut Option<(Array2<f32>, Array2<f32>)>,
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

        let qg = a.q_proj.matmul(x); // [seq, nh * 2hd] = per head [q | gate]
        let k_raw = a.k_proj.matmul(x); // [seq, nkv * hd]
        let v_new = a.v_proj.matmul(x);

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
        let (k, v) = match cache.take() {
            Some((ck, cv)) => (
                ndarray::concatenate(Axis(0), &[ck.view(), k_new.view()]).unwrap(),
                ndarray::concatenate(Axis(0), &[cv.view(), v_new.view()]).unwrap(),
            ),
            None => (k_new, v_new),
        };
        let kv_len = k.nrows();
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nh / nkv;
        let mut out = Array2::zeros((seq, nh * hd));
        let mut scores = vec![0f32; kv_len];
        for h in 0..nh {
            let kh = h / rep;
            for t in 0..seq {
                let qpos = pos_offset + t;
                let last = qpos.min(kv_len - 1);
                let q_row = q.row(t);
                let qv = &q_row.as_slice().unwrap()[h * hd..(h + 1) * hd];
                let mut max = f32::NEG_INFINITY;
                for (j, score) in scores.iter_mut().enumerate().take(last + 1) {
                    let k_row = k.row(j);
                    let kv = &k_row.as_slice().unwrap()[kh * hd..(kh + 1) * hd];
                    let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    *score = s;
                    max = max.max(s);
                }
                // Only causally valid raw scores: masked/future slots would create false repeats.
                repeat_probe::observe(layer_index, h, qpos, &scores[..=last]);
                let mut denom = 0f32;
                for score in scores.iter_mut().take(last + 1) {
                    *score = (*score - max).exp();
                    denom += *score;
                }
                let g_row = gate.row(t);
                let mut o = out.row_mut(t);
                let o = &mut o.as_slice_mut().unwrap()[h * hd..(h + 1) * hd];
                for (j, &score) in scores.iter().enumerate().take(last + 1) {
                    let w = score / denom;
                    let v_row = v.row(j);
                    let vv = &v_row.as_slice().unwrap()[kh * hd..(kh + 1) * hd];
                    for d in 0..hd {
                        o[d] += w * vv[d];
                    }
                }
                for d in 0..hd {
                    o[d] *= sigmoid(g_row[h * hd + d]);
                }
            }
        }
        *cache = Some((k, v));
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
                    &bytes,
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
            QuantLinear::from_packed(bytes, 1, cols, cfg, scales, biases).is_err()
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
            loader.quantized("q", cfg).unwrap().row(0),
            old.dequantize().row(0).to_vec()
        );
        assert_eq!(
            loader.quantized("q", cfg).unwrap().row(0),
            old.dequantize().row(0).to_vec()
        );
        assert!(loader.quantized("missing", cfg).is_err());
        loader.header.get_mut("q.biases").unwrap().shape = vec![1, 2];
        assert!(matches!(
            loader.quantized("q", cfg),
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
            &bytes,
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
                    let w0 = r * q.words_per_row;
                    let wpr = q.words_per_row;
                    let expect = row_dot_scalar(
                        &q.sign[w0..w0 + wpr],
                        q.nonzero.as_ref().map(|n| &n[w0..w0 + wpr]),
                        &q.scales[r * q.groups()..(r + 1) * q.groups()],
                        &xr,
                        group / 64,
                    );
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
}
