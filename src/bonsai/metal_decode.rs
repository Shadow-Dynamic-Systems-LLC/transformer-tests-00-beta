//! M2 of the Metal path: a whole decode token per command buffer. Every weight lives in
//! shared-storage buffers once; `GpuDecoder::step` encodes embedding → 64 layers → LM head as
//! ~850 serial dispatches (one compute encoder, so each dispatch sees the previous one's
//! writes) and reads back only the logits. Activations are f32; the packed matvec is the M1
//! kernel. GDN conv/SSM state and the attention KV cache stay resident on the GPU, and can
//! be seeded from a CPU `BonsaiState` after a CPU prefill.
//!
//! Layout matches the CPU path exactly (same tensor orders, same eps conventions), so the
//! per-layer captures compare directly against the mlx oracle dumps.

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};

use super::metal_gemv::{GpuLinear, QMV_SOURCE};
use super::{BonsaiConfig, BonsaiModel, BonsaiState, Mixer, Proj, QuantLinear};

const SOURCE: &str = r#"
struct Dims { uint n; uint rows; uint cols; uint extra; };

kernel void add_capture(device float* h [[buffer(0)]], device const float* d [[buffer(1)]],
                        device float* cap [[buffer(2)]], constant Dims& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float v = h[i] + d[i];
    h[i] = v;
    cap[i] = v;
}

kernel void silu_mul(device const float* gu [[buffer(0)]], device float* out [[buffer(1)]],
                     constant Dims& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float g = gu[i];
    out[i] = g / (1.f + exp(-g)) * gu[p.n + i];
}

// Dequantised row `p.rows` of a packed table: n = cols, cols = group, extra = ternary.
kernel void embed_row(device const uchar* codes [[buffer(0)]], device const float* scales [[buffer(1)]],
                      device float* out [[buffer(2)]], constant Dims& p [[buffer(3)]],
                      uint c [[thread_position_in_grid]]) {
    if (c >= p.n) return;
    const uint groups = p.n / p.cols;
    const float s = scales[p.rows * groups + c / p.cols];
    float t;
    if (p.extra) {
        const uint byte = codes[p.rows * (p.n / 4) + c / 4];
        t = float((byte >> (2 * (c & 3))) & 3u) - 1.f;
    } else {
        const uint byte = codes[p.rows * (p.n / 8) + c / 8];
        t = ((byte >> (c & 7)) & 1u) ? 1.f : -1.f;
    }
    out[c] = s * t;
}

// Block-1024 Sylvester WHT scaled 1/32: forward = H·(signs ⊙ x), inverse = signs ⊙ H·x.
struct HParams { uint inverse; };
kernel void hadamard(device const float* x [[buffer(0)]], device const float* signs [[buffer(1)]],
                     device float* y [[buffer(2)]], constant HParams& p [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint blk [[threadgroup_position_in_grid]]) {
    threadgroup float buf[1024];
    const uint i = blk * 1024 + tid;
    float v = x[i];
    if (!p.inverse) v *= signs[i];
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < 1024; h <<= 1) {
        const float a = buf[tid];
        const float b = buf[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    v = buf[tid] * (1.f / 32.f);
    if (p.inverse) v *= signs[i];
    y[i] = v;
}

// One threadgroup per row of `dim` elements.
struct NParams { uint dim; float eps; };
kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* y [[buffer(2)]], constant NParams& p [[buffer(3)]],
                    uint tid [[thread_position_in_threadgroup]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tpg [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    device const float* xr = x + row * p.dim;
    float s = 0.f;
    for (uint i = tid; i < p.dim; i += tpg) { const float v = xr[i]; s += v * v; }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (tpg + 31) / 32;
    float tot = 0.f;
    for (uint k = 0; k < nsg; k++) tot += part[k];
    const float inv = rsqrt(tot / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tpg) y[row * p.dim + i] = xr[i] * inv * w[i];
}

// Dense f32 matvec, one simdgroup per row (the GDN control projections).
kernel void dense_mv(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant Dims& p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) return;
    device const float4* wr = (device const float4*)(w + row * p.cols);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.f;
    for (uint c = lane; c < p.cols / 4; c += 32) acc += dot(wr[c], x4[c]);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Depthwise causal conv over [state ; qkv] + SiLU, shifting the state. w: [conv_dim, kernel].
struct ConvParams { uint conv_dim; uint ksize; };
kernel void gdn_conv(device const float* w [[buffer(0)]], device float* state [[buffer(1)]],
                     device const float* qkv [[buffer(2)]], device float* out [[buffer(3)]],
                     constant ConvParams& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.conv_dim) return;
    const uint k = p.ksize;
    float acc = 0.f;
    for (uint j = 0; j + 1 < k; j++) {
        const float v = state[j * p.conv_dim + c];
        acc += w[c * k + j] * v;
        if (j > 0) state[(j - 1) * p.conv_dim + c] = v;
    }
    const float xn = qkv[c];
    acc += w[c * k + k - 1] * xn;
    state[(k - 2) * p.conv_dim + c] = xn;
    out[c] = acc / (1.f + exp(-acc));
}

// Per key head: q ← q/sqrt(Σq²+dk·1e-6)·qscale, k likewise (mlx-lm's eps-on-the-mean form).
struct L2Params { uint key_dim; uint dk; uint hk; float qscale; };
kernel void gdn_l2norm(device const float* conv [[buffer(0)]], device float* qn [[buffer(1)]],
                       device float* kn [[buffer(2)]], constant L2Params& p [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint which = tg / p.hk;
    const uint h = tg % p.hk;
    device const float* src = conv + which * p.key_dim + h * p.dk;
    float s = 0.f;
    for (uint d = lane; d < p.dk; d += 32) { const float v = src[d]; s += v * v; }
    s = simd_sum(s);
    const float inv = rsqrt(s + float(p.dk) * 1e-6f) * (which ? 1.f : p.qscale);
    device float* dst = (which ? kn : qn) + h * p.dk;
    for (uint d = lane; d < p.dk; d += 32) dst[d] = src[d] * inv;
}

// Gated delta rule, one threadgroup (dv threads) per value head: S ← decay·S;
// delta = (v − Sᵀk)·beta; S += k ⊗ delta; out = Sᵀq; then rms_norm(out)·w·silu(z).
struct RecParams { uint dk; uint dv; uint hk; uint hv; uint key_dim; float eps; };
kernel void gdn_recurrence(device float* S [[buffer(0)]], device const float* qn [[buffer(1)]],
                           device const float* kn [[buffer(2)]], device const float* conv [[buffer(3)]],
                           device const float* z [[buffer(4)]], device const float* a [[buffer(5)]],
                           device const float* b [[buffer(6)]], device const float* a_log [[buffer(7)]],
                           device const float* dt_bias [[buffer(8)]], device const float* nw [[buffer(9)]],
                           device float* core [[buffer(10)]], constant RecParams& p [[buffer(11)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint j [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float kq[2][256];
    threadgroup float part[8];
    const uint kh = h / (p.hv / p.hk);
    for (uint i = j; i < p.dk; i += p.dv) {
        kq[0][i] = kn[kh * p.dk + i];
        kq[1][i] = qn[kh * p.dk + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = 1.f / (1.f + exp(-b[h]));
    const float x = a[h] + dt_bias[h];
    const float sp = x > 20.f ? x : log(1.f + exp(x));
    const float decay = exp(-exp(a_log[h]) * sp);
    device float* s = S + h * p.dk * p.dv;
    float mem = 0.f;
    for (uint i = 0; i < p.dk; i++) {
        const float v = s[i * p.dv + j] * decay;
        s[i * p.dv + j] = v;
        mem += v * kq[0][i];
    }
    const float delta = (conv[2 * p.key_dim + h * p.dv + j] - mem) * beta;
    float o = 0.f;
    for (uint i = 0; i < p.dk; i++) {
        const float v = s[i * p.dv + j] + kq[0][i] * delta;
        s[i * p.dv + j] = v;
        o += v * kq[1][i];
    }
    const float ss = simd_sum(o * o);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint k = 0; k < (p.dv + 31) / 32; k++) tot += part[k];
    const float inv = rsqrt(tot / float(p.dv) + p.eps);
    const float zz = z[h * p.dv + j];
    core[h * p.dv + j] = o * inv * nw[j] * zz / (1.f + exp(-zz));
}

// Attention prep: threadgroups [0,nh) = query heads (norm, RoPE, gate split), [nh,nh+nkv) =
// key heads (norm, RoPE, cache write), [nh+nkv, nh+2nkv) = value heads (cache write).
struct AttnPrep { uint nh; uint nkv; uint hd; uint rhalf; uint pos; uint kvw; float eps; };
kernel void attn_prep(device const float* qg [[buffer(0)]], device const float* kraw [[buffer(1)]],
                      device const float* vnew [[buffer(2)]], device const float* qnw [[buffer(3)]],
                      device const float* knw [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
                      device float* q [[buffer(6)]], device float* gate [[buffer(7)]],
                      device float* kc [[buffer(8)]], device float* vc [[buffer(9)]],
                      constant AttnPrep& p [[buffer(10)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint d [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float head[256];
    threadgroup float part[8];
    const uint hd = p.hd;
    if (tg < p.nh) {
        head[d] = qg[tg * 2 * hd + d];
        gate[tg * hd + d] = qg[tg * 2 * hd + hd + d];
    } else if (tg < p.nh + p.nkv) {
        head[d] = kraw[(tg - p.nh) * hd + d];
    } else {
        const uint h = tg - p.nh - p.nkv;
        vc[p.pos * p.kvw + h * hd + d] = vnew[h * hd + d];
        return;
    }
    device const float* w = tg < p.nh ? qnw : knw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = simd_sum(head[d] * head[d]);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint k = 0; k < (hd + 31) / 32; k++) tot += part[k];
    const float inv = rsqrt(tot / float(hd) + p.eps);
    head[d] = head[d] * inv * w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < p.rhalf) {
        const float ang = float(p.pos) * inv_freq[d];
        const float c = cos(ang), s = sin(ang);
        const float x1 = head[d], x2 = head[d + p.rhalf];
        head[d] = x1 * c - x2 * s;
        head[d + p.rhalf] = x2 * c + x1 * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg < p.nh) q[tg * hd + d] = head[d];
    else kc[p.pos * p.kvw + (tg - p.nh) * hd + d] = head[d];
}

// Causal softmax attention over the cache for one head per threadgroup (hd threads), then
// the sigmoid output gate. kv_len ≤ 4096 (threadgroup score buffer).
struct AttnStep { uint nh; uint nkv; uint hd; uint kv_len; uint kvw; float scale; };
kernel void attn_step(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                      device const float* kc [[buffer(2)]], device const float* vc [[buffer(3)]],
                      device float* out [[buffer(4)]], constant AttnStep& p [[buffer(5)]],
                      uint h [[threadgroup_position_in_grid]],
                      uint d [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qh[256];
    threadgroup float sc[4096];
    threadgroup float part[8];
    const uint hd = p.hd;
    const uint kh = h / (p.nh / p.nkv);
    const uint nsg = (hd + 31) / 32;
    qh[d] = q[h * hd + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = d; j < p.kv_len; j += hd) {
        device const float* k = kc + j * p.kvw + kh * hd;
        float s = 0.f;
        for (uint e = 0; e < hd; e++) s += qh[e] * k[e];
        s *= p.scale;
        sc[j] = s;
        mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (lane == 0) part[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = part[0];
    for (uint k = 1; k < nsg; k++) mx = max(mx, part[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (uint j = d; j < p.kv_len; j += hd) {
        const float e = exp(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denom = 0.f;
    for (uint k = 0; k < nsg; k++) denom += part[k];
    float o = 0.f;
    for (uint j = 0; j < p.kv_len; j++) o += sc[j] * vc[j * p.kvw + kh * hd + d];
    const float g = gate[h * hd + d];
    out[h * hd + d] = o / denom / (1.f + exp(-g));
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Dims {
    n: u32,
    rows: u32,
    cols: u32,
    extra: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QmvParams {
    rows: u32,
    cols: u32,
    group: u32,
    n: u32,
}

struct Pipes {
    qmv_ternary: ComputePipelineState,
    qmv_binary: ComputePipelineState,
    add_capture: ComputePipelineState,
    silu_mul: ComputePipelineState,
    embed_row: ComputePipelineState,
    hadamard: ComputePipelineState,
    rmsnorm: ComputePipelineState,
    dense_mv: ComputePipelineState,
    gdn_conv: ComputePipelineState,
    gdn_l2norm: ComputePipelineState,
    gdn_recurrence: ComputePipelineState,
    attn_prep: ComputePipelineState,
    attn_step: ComputePipelineState,
}

/// Packed matrix plus its Hadamard signs (block 1024) when the pack is rotated.
struct GpuQuant {
    lin: GpuLinear,
    signs: Option<Buffer>,
}

enum GpuProj {
    Quant(GpuQuant),
    Dense { w: Buffer, rows: usize, cols: usize },
}

enum GpuMixer {
    Gdn {
        qkv: GpuQuant,
        z: GpuQuant,
        a: GpuProj,
        b: GpuProj,
        conv_w: Buffer,
        a_log: Buffer,
        dt_bias: Buffer,
        norm_w: Buffer,
        out: GpuQuant,
        /// `[kernel-1, conv_dim]`
        conv_state: Buffer,
        /// `[hv, dk, dv]`
        ssm: Buffer,
    },
    Attn {
        q: GpuQuant,
        k: GpuQuant,
        v: GpuQuant,
        o: GpuQuant,
        q_norm: Buffer,
        k_norm: Buffer,
        /// `[max_kv, nkv * hd]`
        kc: Buffer,
        vc: Buffer,
    },
}

struct GpuLayer {
    in_norm: Buffer,
    post_norm: Buffer,
    mixer: GpuMixer,
    gate: GpuQuant,
    up: GpuQuant,
    down: GpuQuant,
}

/// Scratch activations, sized for the largest use.
struct Bufs {
    h: Buffer,
    xn: Buffer,
    xr: Buffer,
    mix: Buffer,
    /// `[2, intermediate]`: gate | up
    gu: Buffer,
    inner: Buffer,
    inner_r: Buffer,
    /// GDN: qkv `[conv_dim]`; attention: q|gate `[nh*2hd]`, k `[nkv*hd]`, v `[nkv*hd]`
    proj: Buffer,
    z: Buffer,
    ab: Buffer,
    conv_out: Buffer,
    qn: Buffer,
    kn: Buffer,
    core: Buffer,
    core_r: Buffer,
    attn_q: Buffer,
    attn_gate: Buffer,
    attn_out: Buffer,
    logits: Buffer,
    /// `[layers, hidden]`: each layer's output for the last step.
    capture: Buffer,
    inv_freq: Buffer,
}

pub struct GpuDecoder {
    device: Device,
    queue: CommandQueue,
    pipes: Pipes,
    cfg: BonsaiConfig,
    embed: GpuQuant,
    lm_head: GpuQuant,
    final_norm: Buffer,
    layers: Vec<GpuLayer>,
    bufs: Bufs,
    max_kv: usize,
    /// Tokens already in the state (next token's position).
    pub pos: usize,
}

const MAX_KV_KERNEL: usize = 4096;

impl GpuDecoder {
    /// Upload `model` (all layers must be loaded) and allocate state for `max_kv` positions.
    pub fn new(model: &BonsaiModel, max_kv: usize) -> Result<Self, String> {
        if model.lm_head.is_none() {
            return Err("GpuDecoder needs the full model (lm_head)".into());
        }
        if max_kv == 0 || max_kv > MAX_KV_KERNEL {
            return Err(format!("max_kv must be in 1..={MAX_KV_KERNEL}"));
        }
        let device = Device::system_default().ok_or("no Metal device")?;
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let src = format!("{QMV_SOURCE}\n{SOURCE}");
        let lib = device
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("metal compile: {e}"))?;
        let pipe = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("{name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{name}: {e}"))
        };
        let pipes = Pipes {
            qmv_ternary: pipe("qmv_ternary_1")?,
            qmv_binary: pipe("qmv_binary_1")?,
            add_capture: pipe("add_capture")?,
            silu_mul: pipe("silu_mul")?,
            embed_row: pipe("embed_row")?,
            hadamard: pipe("hadamard")?,
            rmsnorm: pipe("rmsnorm")?,
            dense_mv: pipe("dense_mv")?,
            gdn_conv: pipe("gdn_conv")?,
            gdn_l2norm: pipe("gdn_l2norm")?,
            gdn_recurrence: pipe("gdn_recurrence")?,
            attn_prep: pipe("attn_prep")?,
            attn_step: pipe("attn_step")?,
        };
        if pipes.hadamard.max_total_threads_per_threadgroup() < 1024 {
            return Err("hadamard kernel needs 1024-thread threadgroups".into());
        }
        let cfg = model.config.clone();
        if cfg.head_dim > 256 || cfg.linear_key_head_dim > 256 || cfg.linear_value_head_dim > 256 {
            return Err("head dims above 256 are not supported by the GPU kernels".into());
        }
        let queue = device.new_command_queue();
        let up = Uploader { device: &device };
        let quant = |q: &QuantLinear| -> Result<GpuQuant, String> { up.quant(q) };
        let proj = |p: &Proj| -> Result<GpuProj, String> {
            Ok(match p {
                Proj::Quant(q) => GpuProj::Quant(up.quant(q)?),
                Proj::Dense(w) => GpuProj::Dense {
                    w: up.f32(w.as_standard_layout().as_slice().unwrap()),
                    rows: w.nrows(),
                    cols: w.ncols(),
                },
            })
        };
        let (dk, dv) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        let hv = cfg.linear_num_value_heads;
        let kvw = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let mixer = match &layer.mixer {
                Mixer::Gdn(g) => GpuMixer::Gdn {
                    qkv: quant(&g.in_proj_qkv)?,
                    z: quant(&g.in_proj_z)?,
                    a: proj(&g.in_proj_a)?,
                    b: proj(&g.in_proj_b)?,
                    conv_w: up.f32(g.conv1d.as_standard_layout().as_slice().unwrap()),
                    a_log: up.f32(&g.a_log),
                    dt_bias: up.f32(&g.dt_bias),
                    norm_w: up.f32(&g.norm_weight),
                    out: quant(&g.out_proj)?,
                    conv_state: up.zeros((cfg.linear_conv_kernel_dim - 1) * cfg.conv_dim()),
                    ssm: up.zeros(hv * dk * dv),
                },
                Mixer::Attn(a) => GpuMixer::Attn {
                    q: quant(&a.q_proj)?,
                    k: quant(&a.k_proj)?,
                    v: quant(&a.v_proj)?,
                    o: quant(&a.o_proj)?,
                    q_norm: up.f32(&a.q_norm),
                    k_norm: up.f32(&a.k_norm),
                    kc: up.zeros(max_kv * kvw),
                    vc: up.zeros(max_kv * kvw),
                },
            };
            layers.push(GpuLayer {
                in_norm: up.f32(&layer.input_layernorm),
                post_norm: up.f32(&layer.post_attention_layernorm),
                mixer,
                gate: quant(&layer.gate_proj)?,
                up: quant(&layer.up_proj)?,
                down: quant(&layer.down_proj)?,
            });
        }
        let rot = cfg.rotary_dim();
        let half = rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / rot as f32))
            .collect();
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let proj_len = cfg
            .conv_dim()
            .max(cfg.num_attention_heads * 2 * cfg.head_dim + 2 * kvw);
        let bufs = Bufs {
            h: up.zeros(hidden),
            xn: up.zeros(hidden),
            xr: up.zeros(hidden),
            mix: up.zeros(hidden),
            gu: up.zeros(2 * inter),
            inner: up.zeros(inter),
            inner_r: up.zeros(inter),
            proj: up.zeros(proj_len),
            z: up.zeros(cfg.value_dim()),
            ab: up.zeros(2 * hv),
            conv_out: up.zeros(cfg.conv_dim()),
            qn: up.zeros(cfg.key_dim()),
            kn: up.zeros(cfg.key_dim()),
            core: up.zeros(cfg.value_dim()),
            core_r: up.zeros(cfg.value_dim().max(cfg.num_attention_heads * cfg.head_dim)),
            attn_q: up.zeros(cfg.num_attention_heads * cfg.head_dim),
            attn_gate: up.zeros(cfg.num_attention_heads * cfg.head_dim),
            attn_out: up.zeros(cfg.num_attention_heads * cfg.head_dim),
            logits: up.zeros(cfg.vocab_size),
            capture: up.zeros(model.layers.len() * hidden),
            inv_freq: up.f32(&inv_freq),
        };
        Ok(Self {
            embed: quant(&model.embed_tokens)?,
            lm_head: quant(model.lm_head.as_ref().unwrap())?,
            final_norm: up.f32(&model.final_norm),
            device,
            queue,
            pipes,
            cfg,
            layers,
            bufs,
            max_kv,
            pos: 0,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes of packed weights (codes + scales) streamed per token.
    pub fn weight_bytes(&self) -> usize {
        let q = |g: &GpuQuant| g.lin.weight_bytes();
        let mut total = q(&self.lm_head);
        for l in &self.layers {
            total += q(&l.gate) + q(&l.up) + q(&l.down);
            total += match &l.mixer {
                GpuMixer::Gdn { qkv, z, out, .. } => q(qkv) + q(z) + q(out),
                GpuMixer::Attn { q: qq, k, v, o, .. } => q(qq) + q(k) + q(v) + q(o),
            };
        }
        total
    }

    /// Forget all state (position 0).
    pub fn reset(&mut self) {
        for l in &self.layers {
            match &l.mixer {
                GpuMixer::Gdn {
                    conv_state, ssm, ..
                } => {
                    zero(conv_state);
                    zero(ssm);
                }
                GpuMixer::Attn { kc, vc, .. } => {
                    zero(kc);
                    zero(vc);
                }
            }
        }
        self.pos = 0;
    }

    /// Seed the GPU state from a CPU state (after a CPU prefill of the same model).
    pub fn load_state(&mut self, state: &BonsaiState) -> Result<(), String> {
        if state.pos > self.max_kv {
            return Err(format!(
                "state has {} positions, max_kv is {}",
                state.pos, self.max_kv
            ));
        }
        self.reset();
        for (i, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                GpuMixer::Gdn {
                    conv_state, ssm, ..
                } => {
                    if let Some((conv, s)) = state.gdn(i) {
                        write(conv_state, conv.as_standard_layout().as_slice().unwrap());
                        write(ssm, s);
                    }
                }
                GpuMixer::Attn { kc, vc, .. } => {
                    let kv = state.kv(i);
                    write(kc, kv.keys());
                    write(vc, kv.values());
                }
            }
        }
        self.pos = state.pos;
        Ok(())
    }

    /// Per-layer outputs of the last `step`, `[layers, hidden]`.
    pub fn layer_outputs(&self) -> &[f32] {
        read(&self.bufs.capture)
    }

    /// Run `token` at the current position; returns the logits and advances the position.
    pub fn step(&mut self, token: u32) -> Result<&[f32], String> {
        if self.pos >= self.max_kv {
            return Err(format!("KV cache full ({} positions)", self.max_kv));
        }
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let b = &self.bufs;
        // Embedding row, back-rotated when the table is folded.
        self.embed_row(enc, token);
        for (i, layer) in self.layers.iter().enumerate() {
            self.rmsnorm(enc, &b.h, &layer.in_norm, &b.xn, hidden, 1);
            match &layer.mixer {
                GpuMixer::Gdn {
                    qkv,
                    z,
                    a,
                    b: bb,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out,
                    conv_state,
                    ssm,
                } => {
                    let x = self.rotated(enc, qkv, &b.xn, &b.xr);
                    self.qmv(enc, qkv, x, &b.proj, 0);
                    self.qmv(enc, z, x, &b.z, 0);
                    let hv = cfg.linear_num_value_heads;
                    self.proj(enc, a, &b.xn, &b.xr, &b.ab, 0);
                    self.proj(enc, bb, &b.xn, &b.xr, &b.ab, hv);
                    self.gdn_conv(enc, conv_w, conv_state, &b.proj, &b.conv_out);
                    self.gdn_l2norm(enc, &b.conv_out, &b.qn, &b.kn);
                    self.gdn_recurrence(enc, ssm, a_log, dt_bias, norm_w);
                    let c = self.rotated(enc, out, &b.core, &b.core_r);
                    self.qmv(enc, out, c, &b.mix, 0);
                }
                GpuMixer::Attn {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    kc,
                    vc,
                } => {
                    let x = self.rotated(enc, q, &b.xn, &b.xr);
                    let (nh, nkv, hd) = (
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    let qg_len = nh * 2 * hd;
                    self.qmv(enc, q, x, &b.proj, 0);
                    self.qmv(enc, k, x, &b.proj, qg_len);
                    self.qmv(enc, v, x, &b.proj, qg_len + nkv * hd);
                    self.attn_prep(enc, q_norm, k_norm, kc, vc, qg_len, nkv * hd);
                    self.attn_step(enc, kc, vc);
                    let c = self.rotated(enc, o, &b.attn_out, &b.core_r);
                    self.qmv(enc, o, c, &b.mix, 0);
                }
            }
            self.add(enc, &b.mix, i, hidden);
            self.rmsnorm(enc, &b.h, &layer.post_norm, &b.xn, hidden, 1);
            let x = self.rotated(enc, &layer.gate, &b.xn, &b.xr);
            let inter = cfg.intermediate_size;
            self.qmv(enc, &layer.gate, x, &b.gu, 0);
            self.qmv(enc, &layer.up, x, &b.gu, inter);
            self.elementwise(enc, &self.pipes.silu_mul, &[&b.gu, &b.inner], inter);
            let xi = self.rotated(enc, &layer.down, &b.inner, &b.inner_r);
            self.qmv(enc, &layer.down, xi, &b.mix, 0);
            self.add(enc, &b.mix, i, hidden);
        }
        self.rmsnorm(enc, &b.h, &self.final_norm, &b.xn, hidden, 1);
        let x = self.rotated(enc, &self.lm_head, &b.xn, &b.xr);
        self.qmv(enc, &self.lm_head, x, &b.logits, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        self.pos += 1;
        Ok(read(&self.bufs.logits))
    }

    // -----------------------------------------------------------------------
    // Encoders
    // -----------------------------------------------------------------------

    fn embed_row(&self, enc: &ComputeCommandEncoderRef, token: u32) {
        let e = &self.embed;
        let n = e.lin.cols;
        let p = Dims {
            n: n as u32,
            rows: token,
            cols: e.lin.group as u32,
            extra: e.lin.ternary as u32,
        };
        enc.set_compute_pipeline_state(&self.pipes.embed_row);
        enc.set_buffer(0, Some(&e.lin.codes), 0);
        enc.set_buffer(1, Some(&e.lin.scales), 0);
        enc.set_buffer(2, Some(&self.bufs.h), 0);
        set_bytes(enc, 3, &p);
        dispatch_1d(enc, n, 256);
        if let Some(signs) = &e.signs {
            self.hadamard(enc, &self.bufs.h, signs, &self.bufs.h, n, true);
        }
    }

    /// `x` in the basis `q` is stored in: rotated into `target` when `q` is folded.
    fn rotated<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &GpuQuant,
        x: &'a Buffer,
        target: &'a Buffer,
    ) -> &'a Buffer {
        match &q.signs {
            None => x,
            Some(signs) => {
                self.hadamard(enc, x, signs, target, q.lin.cols, false);
                target
            }
        }
    }

    fn hadamard(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        signs: &Buffer,
        y: &Buffer,
        n: usize,
        inverse: bool,
    ) {
        let p = inverse as u32;
        enc.set_compute_pipeline_state(&self.pipes.hadamard);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(signs), 0);
        enc.set_buffer(2, Some(y), 0);
        set_bytes(enc, 3, &p);
        enc.dispatch_thread_groups(
            MTLSize::new((n / 1024) as u64, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
    }

    fn rmsnorm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        dim: usize,
        rows: usize,
    ) {
        #[repr(C)]
        struct P {
            dim: u32,
            eps: f32,
        }
        let p = P {
            dim: dim as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.set_compute_pipeline_state(&self.pipes.rmsnorm);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(w), 0);
        enc.set_buffer(2, Some(y), 0);
        set_bytes(enc, 3, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(dim.min(1024) as u64, 1, 1),
        );
    }

    /// `y[y_off..] = W x` for one token.
    fn qmv(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &GpuQuant,
        x: &Buffer,
        y: &Buffer,
        y_off: usize,
    ) {
        let w = &q.lin;
        let p = QmvParams {
            rows: w.rows as u32,
            cols: w.cols as u32,
            group: w.group as u32,
            n: 1,
        };
        enc.set_compute_pipeline_state(if w.ternary {
            &self.pipes.qmv_ternary
        } else {
            &self.pipes.qmv_binary
        });
        enc.set_buffer(0, Some(&w.codes), 0);
        enc.set_buffer(1, Some(&w.scales), 0);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y), (y_off * 4) as u64);
        set_bytes(enc, 4, &p);
        let rows_per_tg = 16u64;
        enc.dispatch_thread_groups(
            MTLSize::new((w.rows as u64).div_ceil(rows_per_tg), 1, 1),
            MTLSize::new(32 * rows_per_tg, 1, 1),
        );
    }

    /// Control projection: packed (rotated input if folded) or dense on the raw input.
    fn proj(
        &self,
        enc: &ComputeCommandEncoderRef,
        p: &GpuProj,
        xn: &Buffer,
        xr: &Buffer,
        y: &Buffer,
        y_off: usize,
    ) {
        match p {
            GpuProj::Quant(q) => {
                let x = self.rotated(enc, q, xn, xr);
                self.qmv(enc, q, x, y, y_off);
            }
            GpuProj::Dense { w, rows, cols } => {
                let d = Dims {
                    n: 0,
                    rows: *rows as u32,
                    cols: *cols as u32,
                    extra: 0,
                };
                enc.set_compute_pipeline_state(&self.pipes.dense_mv);
                enc.set_buffer(0, Some(w), 0);
                enc.set_buffer(1, Some(xn), 0);
                enc.set_buffer(2, Some(y), (y_off * 4) as u64);
                set_bytes(enc, 3, &d);
                enc.dispatch_thread_groups(
                    MTLSize::new(*rows as u64, 1, 1),
                    MTLSize::new(32, 1, 1),
                );
            }
        }
    }

    fn elementwise(
        &self,
        enc: &ComputeCommandEncoderRef,
        pipe: &ComputePipelineState,
        bufs: &[&Buffer],
        n: usize,
    ) {
        let d = Dims {
            n: n as u32,
            rows: 0,
            cols: 0,
            extra: 0,
        };
        enc.set_compute_pipeline_state(pipe);
        for (i, b) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        set_bytes(enc, bufs.len() as u64, &d);
        dispatch_1d(enc, n, 256);
    }

    /// `h += d`, capturing the new `h` into the layer's capture slot.
    fn add(&self, enc: &ComputeCommandEncoderRef, d: &Buffer, layer: usize, n: usize) {
        let p = Dims {
            n: n as u32,
            rows: 0,
            cols: 0,
            extra: 0,
        };
        enc.set_compute_pipeline_state(&self.pipes.add_capture);
        enc.set_buffer(0, Some(&self.bufs.h), 0);
        enc.set_buffer(1, Some(d), 0);
        enc.set_buffer(2, Some(&self.bufs.capture), (layer * n * 4) as u64);
        set_bytes(enc, 3, &p);
        dispatch_1d(enc, n, 256);
    }

    fn gdn_conv(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &Buffer,
        state: &Buffer,
        qkv: &Buffer,
        out: &Buffer,
    ) {
        #[repr(C)]
        struct P {
            conv_dim: u32,
            kernel: u32,
        }
        let conv_dim = self.cfg.conv_dim();
        let p = P {
            conv_dim: conv_dim as u32,
            kernel: self.cfg.linear_conv_kernel_dim as u32,
        };
        enc.set_compute_pipeline_state(&self.pipes.gdn_conv);
        enc.set_buffer(0, Some(w), 0);
        enc.set_buffer(1, Some(state), 0);
        enc.set_buffer(2, Some(qkv), 0);
        enc.set_buffer(3, Some(out), 0);
        set_bytes(enc, 4, &p);
        dispatch_1d(enc, conv_dim, 256);
    }

    fn gdn_l2norm(&self, enc: &ComputeCommandEncoderRef, conv: &Buffer, qn: &Buffer, kn: &Buffer) {
        #[repr(C)]
        struct P {
            key_dim: u32,
            dk: u32,
            hk: u32,
            qscale: f32,
        }
        let cfg = &self.cfg;
        let p = P {
            key_dim: cfg.key_dim() as u32,
            dk: cfg.linear_key_head_dim as u32,
            hk: cfg.linear_num_key_heads as u32,
            qscale: 1.0 / (cfg.linear_key_head_dim as f32).sqrt(),
        };
        enc.set_compute_pipeline_state(&self.pipes.gdn_l2norm);
        enc.set_buffer(0, Some(conv), 0);
        enc.set_buffer(1, Some(qn), 0);
        enc.set_buffer(2, Some(kn), 0);
        set_bytes(enc, 3, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(2 * cfg.linear_num_key_heads as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
    }

    fn gdn_recurrence(
        &self,
        enc: &ComputeCommandEncoderRef,
        ssm: &Buffer,
        a_log: &Buffer,
        dt_bias: &Buffer,
        norm_w: &Buffer,
    ) {
        #[repr(C)]
        struct P {
            dk: u32,
            dv: u32,
            hk: u32,
            hv: u32,
            key_dim: u32,
            eps: f32,
        }
        let cfg = &self.cfg;
        let hv = cfg.linear_num_value_heads;
        let p = P {
            dk: cfg.linear_key_head_dim as u32,
            dv: cfg.linear_value_head_dim as u32,
            hk: cfg.linear_num_key_heads as u32,
            hv: hv as u32,
            key_dim: cfg.key_dim() as u32,
            eps: cfg.rms_norm_eps,
        };
        let b = &self.bufs;
        enc.set_compute_pipeline_state(&self.pipes.gdn_recurrence);
        enc.set_buffer(0, Some(ssm), 0);
        enc.set_buffer(1, Some(&b.qn), 0);
        enc.set_buffer(2, Some(&b.kn), 0);
        enc.set_buffer(3, Some(&b.conv_out), 0);
        enc.set_buffer(4, Some(&b.z), 0);
        enc.set_buffer(5, Some(&b.ab), 0);
        enc.set_buffer(6, Some(&b.ab), (hv * 4) as u64);
        enc.set_buffer(7, Some(a_log), 0);
        enc.set_buffer(8, Some(dt_bias), 0);
        enc.set_buffer(9, Some(norm_w), 0);
        enc.set_buffer(10, Some(&b.core), 0);
        set_bytes(enc, 11, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(hv as u64, 1, 1),
            MTLSize::new(cfg.linear_value_head_dim as u64, 1, 1),
        );
    }

    fn attn_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        q_norm: &Buffer,
        k_norm: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        k_off: usize,
        kv_len_each: usize,
    ) {
        #[repr(C)]
        struct P {
            nh: u32,
            nkv: u32,
            hd: u32,
            half: u32,
            pos: u32,
            kvw: u32,
            eps: f32,
        }
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let p = P {
            nh: nh as u32,
            nkv: nkv as u32,
            hd: hd as u32,
            half: (cfg.rotary_dim() / 2) as u32,
            pos: self.pos as u32,
            kvw: (nkv * hd) as u32,
            eps: cfg.rms_norm_eps,
        };
        let b = &self.bufs;
        enc.set_compute_pipeline_state(&self.pipes.attn_prep);
        enc.set_buffer(0, Some(&b.proj), 0);
        enc.set_buffer(1, Some(&b.proj), (k_off * 4) as u64);
        enc.set_buffer(2, Some(&b.proj), ((k_off + kv_len_each) * 4) as u64);
        enc.set_buffer(3, Some(q_norm), 0);
        enc.set_buffer(4, Some(k_norm), 0);
        enc.set_buffer(5, Some(&b.inv_freq), 0);
        enc.set_buffer(6, Some(&b.attn_q), 0);
        enc.set_buffer(7, Some(&b.attn_gate), 0);
        enc.set_buffer(8, Some(kc), 0);
        enc.set_buffer(9, Some(vc), 0);
        set_bytes(enc, 10, &p);
        enc.dispatch_thread_groups(
            MTLSize::new((nh + 2 * nkv) as u64, 1, 1),
            MTLSize::new(hd as u64, 1, 1),
        );
    }

    fn attn_step(&self, enc: &ComputeCommandEncoderRef, kc: &Buffer, vc: &Buffer) {
        #[repr(C)]
        struct P {
            nh: u32,
            nkv: u32,
            hd: u32,
            kv_len: u32,
            kvw: u32,
            scale: f32,
        }
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let p = P {
            nh: nh as u32,
            nkv: nkv as u32,
            hd: hd as u32,
            kv_len: (self.pos + 1) as u32,
            kvw: (nkv * hd) as u32,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let b = &self.bufs;
        enc.set_compute_pipeline_state(&self.pipes.attn_step);
        enc.set_buffer(0, Some(&b.attn_q), 0);
        enc.set_buffer(1, Some(&b.attn_gate), 0);
        enc.set_buffer(2, Some(kc), 0);
        enc.set_buffer(3, Some(vc), 0);
        enc.set_buffer(4, Some(&b.attn_out), 0);
        set_bytes(enc, 5, &p);
        enc.dispatch_thread_groups(MTLSize::new(nh as u64, 1, 1), MTLSize::new(hd as u64, 1, 1));
    }
}

// ---------------------------------------------------------------------------
// Buffer helpers
// ---------------------------------------------------------------------------

struct Uploader<'a> {
    device: &'a Device,
}

impl Uploader<'_> {
    fn f32(&self, data: &[f32]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn zeros(&self, n: usize) -> Buffer {
        let b = self
            .device
            .new_buffer((n.max(1) * 4) as u64, MTLResourceOptions::StorageModeShared);
        zero(&b);
        b
    }

    fn quant(&self, q: &QuantLinear) -> Result<GpuQuant, String> {
        let lin = GpuLinear {
            codes: self.device.new_buffer_with_data(
                q.codes().as_ptr() as *const _,
                q.codes().len() as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            scales: self.f32(q.scales()),
            rows: q.rows,
            cols: q.cols,
            group: q.group,
            ternary: q.is_ternary(),
        };
        let signs = match q.hadamard() {
            None => None,
            Some(h) if h.block == 1024 => Some(self.f32(&h.signs)),
            Some(h) => return Err(format!("Hadamard block {} unsupported (1024)", h.block)),
        };
        Ok(GpuQuant { lin, signs })
    }
}

fn zero(b: &Buffer) {
    // SAFETY: shared-storage buffer of `length` bytes owned by `b`.
    unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize) };
}

fn write(b: &Buffer, data: &[f32]) {
    assert!(data.len() * 4 <= b.length() as usize, "buffer too small");
    // SAFETY: shared-storage buffer at least `data.len()` floats long.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents() as *mut f32, data.len()) };
}

fn read(b: &Buffer) -> &[f32] {
    // SAFETY: shared-storage buffer of `length` bytes, f32-typed by construction.
    unsafe { std::slice::from_raw_parts(b.contents() as *const f32, b.length() as usize / 4) }
}

fn set_bytes<T>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    enc.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        value as *const T as *const _,
    );
}

fn dispatch_1d(enc: &ComputeCommandEncoderRef, n: usize, tg: usize) {
    enc.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(tg) as u64, 1, 1),
        MTLSize::new(tg as u64, 1, 1),
    );
}
