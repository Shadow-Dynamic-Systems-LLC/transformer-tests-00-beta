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
//! plus a per-group f32 scale. Matmuls are scalar bit loops parallelised over
//! output rows with `std::thread::scope`; no SIMD yet.

use std::fs;
use std::path::Path;

use ndarray::{Array2, Axis};

use crate::mlx_quant::{load_quantized, MlxQuantConfig, MlxQuantTensor};
use crate::safetensors::{
    bytes_to_f32_vec_pub, read_header_pub, read_tensor_bytes_pub, SafetensorsLoader,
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
    pub fn from_mlx(t: &MlxQuantTensor) -> Self {
        let (rows, cols) = t.codes.dim();
        assert_eq!(cols % 64, 0, "cols must be a multiple of 64");
        let group = t.group_size;
        assert_eq!(group % 64, 0, "group must be a multiple of 64");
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
        assert_eq!(x.ncols(), self.cols, "matmul: input width mismatch");
        let seq = x.nrows();
        let x = x.as_standard_layout();
        let xs = x.as_slice().unwrap();
        let mut out = vec![0f32; seq * self.rows];
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, self.rows);
        let chunk = self.rows.div_ceil(n_threads);
        let groups = self.groups();
        let words_per_group = self.group / 64;
        std::thread::scope(|scope| {
            let out_ptr = SendPtr(out.as_mut_ptr());
            for t in 0..n_threads {
                let r0 = t * chunk;
                let r1 = ((t + 1) * chunk).min(self.rows);
                if r0 >= r1 {
                    continue;
                }
                scope.spawn(move || {
                    let out_ptr = out_ptr;
                    for r in r0..r1 {
                        for s in 0..seq {
                            let xrow = &xs[s * self.cols..(s + 1) * self.cols];
                            let mut acc = 0f32;
                            for g in 0..groups {
                                let mut gacc = 0f32;
                                for w in 0..words_per_group {
                                    let widx = r * self.words_per_row + g * words_per_group + w;
                                    let base = (g * words_per_group + w) * 64;
                                    let sign = self.sign[widx];
                                    let nz = self.nonzero.as_ref().map_or(u64::MAX, |nz| nz[widx]);
                                    let mut pos = sign & nz;
                                    let mut neg = !sign & nz;
                                    while pos != 0 {
                                        gacc += xrow[base + pos.trailing_zeros() as usize];
                                        pos &= pos - 1;
                                    }
                                    while neg != 0 {
                                        gacc -= xrow[base + neg.trailing_zeros() as usize];
                                        neg &= neg - 1;
                                    }
                                }
                                acc += gacc * self.scales[r * groups + g];
                            }
                            // SAFETY: each (s, r) cell is written by exactly one thread.
                            unsafe { *out_ptr.0.add(s * self.rows + r) = acc };
                        }
                    }
                });
            }
        });
        Array2::from_shape_vec((seq, self.rows), out).unwrap()
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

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

fn load_1d(path: &Path, name: &str) -> Result<Vec<f32>, LoadError> {
    SafetensorsLoader::load_tensor_1d(path, name)?
        .map(|a| a.to_vec())
        .ok_or_else(|| LoadError::MissingWeight(name.to_string()))
}

fn load_conv1d(path: &Path, name: &str) -> Result<Array2<f32>, LoadError> {
    let (header, data_start) = read_header_pub(path)?;
    let info = header
        .get(name)
        .ok_or_else(|| LoadError::MissingWeight(name.to_string()))?;
    // MLX layout [C, K, 1]
    if info.shape.len() != 3 || info.shape[2] != 1 {
        return Err(LoadError::ShapeMismatch {
            name: name.to_string(),
            expected: vec![0, 0, 1],
            found: info.shape.clone(),
        });
    }
    let mut file = fs::File::open(path)?;
    let bytes = read_tensor_bytes_pub(&mut file, info, data_start)?;
    let v = bytes_to_f32_vec_pub(&bytes, info.dtype, info.n_elements())?;
    Array2::from_shape_vec((info.shape[0], info.shape[1]), v)
        .map_err(|e| LoadError::UnsupportedFormat(e.to_string()))
}

impl BonsaiModel {
    /// Load the first `max_layers` (or all) decoder layers. `lm_head` is only
    /// loaded when all layers are.
    pub fn load(dir: &Path, max_layers: Option<usize>) -> Result<Self, LoadError> {
        let config = BonsaiConfig::from_json(&fs::read_to_string(dir.join("config.json"))?)
            .map_err(LoadError::UnsupportedFormat)?;
        let file = dir.join("model.safetensors");
        let q = config.quant;
        let ql = |name: &str| -> Result<QuantLinear, LoadError> {
            Ok(QuantLinear::from_mlx(&load_quantized(&file, name, q)?))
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
                Mixer::Attn(a) => self.attn_forward(a, &normed, &mut state.kv[i], state.pos),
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
            gate.mapv_inplace(silu);
            let up = layer.up_proj.matmul(&normed);
            let inner = gate * up;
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
        g.out_proj.matmul(&core)
    }

    fn attn_forward(
        &self,
        a: &AttnLayer,
        x: &Array2<f32>,
        cache: &mut Option<(Array2<f32>, Array2<f32>)>,
        pos_offset: usize,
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
        a.o_proj.matmul(&out)
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

fn rms_norm(x: &Array2<f32>, w: &[f32], eps: f32) -> Array2<f32> {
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
