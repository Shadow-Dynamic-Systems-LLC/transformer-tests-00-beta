//! M2 of the Metal path: a whole decode token per command buffer. Every weight lives in
//! shared-storage buffers once; `GpuDecoder::step` encodes embedding → 64 layers → LM head as
//! serial dispatches in one compute encoder (each sees the previous one's writes) and reads
//! back only the logits. Activations are f32; the packed matvec is the M1 `qmv16` kernel.
//! GDN conv/SSM state and the attention KV cache stay resident on the GPU and can be seeded
//! from a CPU `BonsaiState` after a CPU prefill.
//!
//! Dispatch count is kept low: matrices sharing an input (gate|up, q|k|v, qkv|z, a|b) are
//! uploaded as one matrix; residual add + RMSNorm + Hadamard rotate is one kernel (the
//! residual ping-pongs between two buffers so every threadgroup can reduce over the whole
//! row); SiLU·up + rotate is one kernel. Per-group scales are f16 where they round-trip.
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

// Sylvester WHT of a 1024-float threadgroup buffer (caller barriers after filling it).
inline void wht1024(threadgroup float* buf, uint tid) {
    for (uint h = 1; h < 1024; h <<= 1) {
        const float a = buf[tid];
        const float b = buf[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

// Block-1024 WHT scaled 1/32: forward = H·(signs ⊙ x), inverse = signs ⊙ H·x.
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
    wht1024(buf, tid);
    v = buf[tid] * (1.f / 32.f);
    if (p.inverse) v *= signs[i];
    y[i] = v;
}

// h2 = h (+ d); cap = h2; yn = rms_norm(h2)·w; y = H·(signs ⊙ yn) when rotate. One
// threadgroup per 1024-block; each reduces the whole row (n floats) redundantly.
struct RnrParams { uint n; uint add; uint rotate; float eps; };
kernel void resid_norm_rot(device const float* h [[buffer(0)]], device const float* d [[buffer(1)]],
                           device float* h2 [[buffer(2)]], device float* cap [[buffer(3)]],
                           device const float* w [[buffer(4)]], device const float* signs [[buffer(5)]],
                           device float* yn [[buffer(6)]], device float* y [[buffer(7)]],
                           constant RnrParams& p [[buffer(8)]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint blk [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[1024];
    threadgroup float part[32];
    const uint base = blk * 1024;
    float ss = 0.f;
    for (uint i = tid; i < p.n; i += 1024) {
        float v = h[i];
        if (p.add) v += d[i];
        ss += v * v;
        if (i == base + tid) {
            h2[i] = v;
            cap[i] = v;
            buf[tid] = v;
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint k = 0; k < 32; k++) tot += part[k];
    const float inv = rsqrt(tot / float(p.n) + p.eps);
    const uint i = base + tid;
    const float v = buf[tid] * inv * w[i];
    yn[i] = v;
    if (!p.rotate) return;
    buf[tid] = v * signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wht1024(buf, tid);
    y[i] = buf[tid] * (1.f / 32.f);
}

// y = rotate(silu(gu[0..n]) ⊙ gu[n..2n]) (or unrotated when !rotate).
kernel void silu_mul_rot(device const float* gu [[buffer(0)]], device const float* signs [[buffer(1)]],
                         device float* y [[buffer(2)]], constant RnrParams& p [[buffer(3)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint blk [[threadgroup_position_in_grid]]) {
    threadgroup float buf[1024];
    const uint i = blk * 1024 + tid;
    const float g = gu[i];
    const float v = g / (1.f + exp(-g)) * gu[p.n + i];
    if (!p.rotate) { y[i] = v; return; }
    buf[tid] = v * signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wht1024(buf, tid);
    y[i] = buf[tid] * (1.f / 32.f);
}

// Dense f32 matvec, four simdgroups per row (the GDN control projections).
kernel void dense_mv(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant Dims& p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint t [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    if (row >= p.rows) return;
    device const float4* wr = (device const float4*)(w + row * p.cols);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.f;
    for (uint c = t; c < p.cols / 4; c += 128) acc += dot(wr[c], x4[c]);
    acc = simd_sum(acc);
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) y[row] = part[0] + part[1] + part[2] + part[3];
}

// Depthwise causal conv over [state ; qkv] + SiLU, shifting the state. w: [conv_dim, ksize].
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

// Gated delta rule, one threadgroup (REC_SPLIT × dv threads) per value head, the dk loop
// split REC_SPLIT ways per column: S ← decay·S; delta = (v − Sᵀk)·beta; S += k ⊗ delta;
// out = Sᵀq; then rms_norm(out)·w·silu(z).
#define REC_SPLIT 4
struct RecParams { uint dk; uint dv; uint hk; uint hv; uint key_dim; float eps; };
kernel void gdn_recurrence(device float* S [[buffer(0)]], device const float* qn [[buffer(1)]],
                           device const float* kn [[buffer(2)]], device const float* conv [[buffer(3)]],
                           device const float* z [[buffer(4)]], device const float* a [[buffer(5)]],
                           device const float* b [[buffer(6)]], device const float* a_log [[buffer(7)]],
                           device const float* dt_bias [[buffer(8)]], device const float* nw [[buffer(9)]],
                           device float* core [[buffer(10)]], constant RecParams& p [[buffer(11)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint t [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float kq[2][256];
    threadgroup float partial[REC_SPLIT][256];
    threadgroup float part[8];
    const uint j = t % p.dv;
    const uint sp = t / p.dv;
    const uint kh = h / (p.hv / p.hk);
    for (uint i = t; i < p.dk; i += REC_SPLIT * p.dv) {
        kq[0][i] = kn[kh * p.dk + i];
        kq[1][i] = qn[kh * p.dk + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = 1.f / (1.f + exp(-b[h]));
    const float x = a[h] + dt_bias[h];
    const float spl = x > 20.f ? x : log(1.f + exp(x));
    const float decay = exp(-exp(a_log[h]) * spl);
    device float* s = S + h * p.dk * p.dv;
    const uint span = p.dk / REC_SPLIT;
    const uint i0 = sp * span;
    float mem = 0.f;
    for (uint i = i0; i < i0 + span; i++) {
        const float v = s[i * p.dv + j] * decay;
        s[i * p.dv + j] = v;
        mem += v * kq[0][i];
    }
    partial[sp][j] = mem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float memt = 0.f;
    for (uint q = 0; q < REC_SPLIT; q++) memt += partial[q][j];
    const float delta = (conv[2 * p.key_dim + h * p.dv + j] - memt) * beta;
    float o = 0.f;
    for (uint i = i0; i < i0 + span; i++) {
        const float v = s[i * p.dv + j] + kq[0][i] * delta;
        s[i * p.dv + j] = v;
        o += v * kq[1][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial[sp][j] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ot = 0.f;
    if (sp == 0) for (uint q = 0; q < REC_SPLIT; q++) ot += partial[q][j];
    const float ss = simd_sum(ot * ot);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sp == 0) {
        float tot = 0.f;
        for (uint k = 0; k < (p.dv + 31) / 32; k++) tot += part[k];
        const float inv = rsqrt(tot / float(p.dv) + p.eps);
        const float zz = z[h * p.dv + j];
        core[h * p.dv + j] = ot * inv * nw[j] * zz / (1.f + exp(-zz));
    }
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
struct Dims {
    n: u32,
    rows: u32,
    cols: u32,
    extra: u32,
}

#[repr(C)]
struct QmvParams {
    rows: u32,
    cols: u32,
    group: u32,
    n: u32,
}

#[repr(C)]
struct RnrParams {
    n: u32,
    add: u32,
    rotate: u32,
    eps: f32,
}

struct Pipes {
    /// Indexed by `ternary + 2 * scales_half`.
    qmv: [ComputePipelineState; 4],
    embed_row: ComputePipelineState,
    hadamard: ComputePipelineState,
    resid_norm_rot: ComputePipelineState,
    silu_mul_rot: ComputePipelineState,
    dense_mv: ComputePipelineState,
    gdn_conv: ComputePipelineState,
    gdn_l2norm: ComputePipelineState,
    gdn_recurrence: ComputePipelineState,
    attn_prep: ComputePipelineState,
    attn_step: ComputePipelineState,
}

/// Packed matrix (possibly several concatenated along rows) plus its Hadamard signs
/// (block 1024) when the pack is rotated.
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
        /// in_proj_qkv | in_proj_z
        qkvz: GpuQuant,
        /// in_proj_a | in_proj_b
        ab: GpuProj,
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
        /// q | k | v
        qkv: GpuQuant,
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
    /// gate | up
    gate_up: GpuQuant,
    down: GpuQuant,
}

/// Scratch activations, sized for the largest use.
struct Bufs {
    /// Residual stream, ping-ponged by `resid_norm_rot`.
    hb: [Buffer; 2],
    xn: Buffer,
    xr: Buffer,
    mix: Buffer,
    /// `[2, intermediate]`: gate | up
    gu: Buffer,
    inner: Buffer,
    /// GDN: qkv `[conv_dim]` | z `[value_dim]`; attention: q|gate `[nh*2hd]` | k | v
    proj: Buffer,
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
    /// Capture sink for the mid-layer residual; also the signs binding when unrotated.
    dummy: Buffer,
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
    /// `BONSAI_GPU_SKIP=a,b`: dispatch categories left out of `step` (timing ablation; the
    /// output is then wrong).
    skip: Vec<String>,
}

const MAX_KV_KERNEL: usize = 4096;
/// Simdgroups per qmv threadgroup (2 rows each).
const QMV_SG: u64 = 2;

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
            qmv: [
                pipe("qmv16_binary")?,
                pipe("qmv16_ternary")?,
                pipe("qmv16_binary_h")?,
                pipe("qmv16_ternary_h")?,
            ],
            embed_row: pipe("embed_row")?,
            hadamard: pipe("hadamard")?,
            resid_norm_rot: pipe("resid_norm_rot")?,
            silu_mul_rot: pipe("silu_mul_rot")?,
            dense_mv: pipe("dense_mv")?,
            gdn_conv: pipe("gdn_conv")?,
            gdn_l2norm: pipe("gdn_l2norm")?,
            gdn_recurrence: pipe("gdn_recurrence")?,
            attn_prep: pipe("attn_prep")?,
            attn_step: pipe("attn_step")?,
        };
        for p in [&pipes.hadamard, &pipes.resid_norm_rot, &pipes.silu_mul_rot] {
            if p.max_total_threads_per_threadgroup() < 1024 {
                return Err("block kernels need 1024-thread threadgroups".into());
            }
        }
        let cfg = model.config.clone();
        if cfg.head_dim > 256
            || cfg.linear_key_head_dim > 256
            || !cfg.linear_key_head_dim.is_multiple_of(4)
            || !cfg.linear_value_head_dim.is_multiple_of(32)
            || cfg.linear_value_head_dim > 256
            || !cfg.hidden_size.is_multiple_of(1024)
            || !cfg.intermediate_size.is_multiple_of(1024)
        {
            return Err("unsupported dims for the GPU kernels".into());
        }
        let queue = device.new_command_queue();
        let up = Uploader { device: &device };
        let (dk, dv) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        let hv = cfg.linear_num_value_heads;
        let kvw = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let mixer = match &layer.mixer {
                Mixer::Gdn(g) => GpuMixer::Gdn {
                    qkvz: up.quant(&[&g.in_proj_qkv, &g.in_proj_z])?,
                    ab: up.proj(&g.in_proj_a, &g.in_proj_b)?,
                    conv_w: up.f32(g.conv1d.as_standard_layout().as_slice().unwrap()),
                    a_log: up.f32(&g.a_log),
                    dt_bias: up.f32(&g.dt_bias),
                    norm_w: up.f32(&g.norm_weight),
                    out: up.quant(&[&g.out_proj])?,
                    conv_state: up.zeros((cfg.linear_conv_kernel_dim - 1) * cfg.conv_dim()),
                    ssm: up.zeros(hv * dk * dv),
                },
                Mixer::Attn(a) => GpuMixer::Attn {
                    qkv: up.quant(&[&a.q_proj, &a.k_proj, &a.v_proj])?,
                    o: up.quant(&[&a.o_proj])?,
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
                gate_up: up.quant(&[&layer.gate_proj, &layer.up_proj])?,
                down: up.quant(&[&layer.down_proj])?,
            });
        }
        let rot = cfg.rotary_dim();
        let half = rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / rot as f32))
            .collect();
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let proj_len = (cfg.conv_dim() + cfg.value_dim())
            .max(cfg.num_attention_heads * 2 * cfg.head_dim + 2 * kvw);
        let bufs = Bufs {
            hb: [up.zeros(hidden), up.zeros(hidden)],
            xn: up.zeros(hidden),
            xr: up.zeros(hidden),
            mix: up.zeros(hidden),
            gu: up.zeros(2 * inter),
            inner: up.zeros(inter),
            proj: up.zeros(proj_len),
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
            dummy: up.zeros(hidden.max(inter)),
            inv_freq: up.f32(&inv_freq),
        };
        Ok(Self {
            embed: up.quant_opt(&[&model.embed_tokens], false)?,
            lm_head: up.quant(&[model.lm_head.as_ref().unwrap()])?,
            final_norm: up.f32(&model.final_norm),
            device,
            queue,
            pipes,
            cfg,
            layers,
            bufs,
            max_kv,
            pos: 0,
            skip: std::env::var("BONSAI_GPU_SKIP")
                .map(|v| v.split(',').map(str::to_string).collect())
                .unwrap_or_default(),
        })
    }

    fn skipped(&self, what: &str) -> bool {
        self.skip.iter().any(|s| s == what)
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes of packed weights (codes + scales) streamed per token.
    pub fn weight_bytes(&self) -> usize {
        let q = |g: &GpuQuant| g.lin.weight_bytes();
        let mut total = q(&self.lm_head);
        for l in &self.layers {
            total += q(&l.gate_up) + q(&l.down);
            total += match &l.mixer {
                GpuMixer::Gdn { qkvz, out, .. } => q(qkvz) + q(out),
                GpuMixer::Attn { qkv, o, .. } => q(qkv) + q(o),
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
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let b = &self.bufs;
        self.embed_row(enc, token);
        // The residual ping-pongs; `pending` is the MLP output still to be added.
        let mut cur = 0usize;
        let mut pending = false;
        for (i, layer) in self.layers.iter().enumerate() {
            let consumer = match &layer.mixer {
                GpuMixer::Gdn { qkvz, .. } => qkvz,
                GpuMixer::Attn { qkv, .. } => qkv,
            };
            let cap = if pending { Some(i - 1) } else { None };
            self.resid_norm_rot(enc, cur, pending, cap, &layer.in_norm, consumer);
            cur ^= 1;
            match &layer.mixer {
                GpuMixer::Gdn {
                    qkvz,
                    ab,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out,
                    conv_state,
                    ssm,
                } => {
                    self.qmv(enc, qkvz, self.xin(qkvz), &b.proj, 0);
                    self.proj(enc, ab, &b.ab);
                    self.gdn_conv(enc, conv_w, conv_state, &b.proj, &b.conv_out);
                    self.gdn_l2norm(enc, &b.conv_out, &b.qn, &b.kn);
                    self.gdn_recurrence(enc, ssm, a_log, dt_bias, norm_w, cfg.conv_dim());
                    let c = self.rotated(enc, out, &b.core, &b.core_r);
                    self.qmv(enc, out, c, &b.mix, 0);
                }
                GpuMixer::Attn {
                    qkv,
                    o,
                    q_norm,
                    k_norm,
                    kc,
                    vc,
                } => {
                    let (nh, nkv, hd) = (
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    self.qmv(enc, qkv, self.xin(qkv), &b.proj, 0);
                    self.attn_prep(enc, q_norm, k_norm, kc, vc, nh * 2 * hd, nkv * hd);
                    self.attn_step(enc, kc, vc);
                    let c = self.rotated(enc, o, &b.attn_out, &b.core_r);
                    self.qmv(enc, o, c, &b.mix, 0);
                }
            }
            self.resid_norm_rot(enc, cur, true, None, &layer.post_norm, &layer.gate_up);
            cur ^= 1;
            let inter = cfg.intermediate_size;
            self.qmv(enc, &layer.gate_up, self.xin(&layer.gate_up), &b.gu, 0);
            self.silu_mul_rot(enc, &layer.down, inter);
            self.qmv(enc, &layer.down, &b.inner, &b.mix, 0);
            pending = true;
        }
        let last = self.layers.len() - 1;
        self.resid_norm_rot(
            enc,
            cur,
            pending,
            Some(last),
            &self.final_norm,
            &self.lm_head,
        );
        self.qmv(enc, &self.lm_head, self.xin(&self.lm_head), &b.logits, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        self.pos += 1;
        Ok(read(&self.bufs.logits))
    }

    // -----------------------------------------------------------------------
    // Encoders
    // -----------------------------------------------------------------------

    /// The normed input in the basis `q` expects (`xr` when `q` is folded, else `xn`).
    fn xin(&self, q: &GpuQuant) -> &Buffer {
        if q.signs.is_some() {
            &self.bufs.xr
        } else {
            &self.bufs.xn
        }
    }

    fn embed_row(&self, enc: &ComputeCommandEncoderRef, token: u32) {
        let e = &self.embed;
        let n = e.lin.cols;
        let p = Dims {
            n: n as u32,
            rows: token,
            cols: e.lin.group as u32,
            extra: e.lin.ternary as u32,
        };
        let h = &self.bufs.hb[0];
        enc.set_compute_pipeline_state(&self.pipes.embed_row);
        enc.set_buffer(0, Some(&e.lin.codes), 0);
        enc.set_buffer(1, Some(&e.lin.scales), 0);
        enc.set_buffer(2, Some(h), 0);
        set_bytes(enc, 3, &p);
        dispatch_1d(enc, n, 256);
        if let Some(signs) = &e.signs {
            self.hadamard(enc, h, signs, h, n, true);
        }
    }

    /// `hb[cur^1] = hb[cur] (+ mix)`, captured into layer `cap`'s slot; `xn` = RMSNorm with
    /// `w`; `xr` = its rotation when `consumer` is folded.
    fn resid_norm_rot(
        &self,
        enc: &ComputeCommandEncoderRef,
        cur: usize,
        add: bool,
        cap: Option<usize>,
        w: &Buffer,
        consumer: &GpuQuant,
    ) {
        if self.skipped("resid_norm_rot") {
            return;
        }
        let b = &self.bufs;
        let n = self.cfg.hidden_size;
        let p = RnrParams {
            n: n as u32,
            add: add as u32,
            rotate: consumer.signs.is_some() as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let (cap_buf, cap_off) = match cap {
            Some(l) => (&b.capture, (l * n * 4) as u64),
            None => (&b.dummy, 0),
        };
        enc.set_compute_pipeline_state(&self.pipes.resid_norm_rot);
        enc.set_buffer(0, Some(&b.hb[cur]), 0);
        enc.set_buffer(1, Some(&b.mix), 0);
        enc.set_buffer(2, Some(&b.hb[cur ^ 1]), 0);
        enc.set_buffer(3, Some(cap_buf), cap_off);
        enc.set_buffer(4, Some(w), 0);
        enc.set_buffer(5, Some(consumer.signs.as_ref().unwrap_or(&b.dummy)), 0);
        enc.set_buffer(6, Some(&b.xn), 0);
        enc.set_buffer(7, Some(&b.xr), 0);
        set_bytes(enc, 8, &p);
        enc.dispatch_thread_groups(
            MTLSize::new((n / 1024) as u64, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
    }

    /// `inner = rotate(silu(gate) ⊙ up)` in the basis `down` expects.
    fn silu_mul_rot(&self, enc: &ComputeCommandEncoderRef, down: &GpuQuant, n: usize) {
        if self.skipped("silu_mul_rot") {
            return;
        }
        let b = &self.bufs;
        let p = RnrParams {
            n: n as u32,
            add: 0,
            rotate: down.signs.is_some() as u32,
            eps: 0.0,
        };
        enc.set_compute_pipeline_state(&self.pipes.silu_mul_rot);
        enc.set_buffer(0, Some(&b.gu), 0);
        enc.set_buffer(1, Some(down.signs.as_ref().unwrap_or(&b.dummy)), 0);
        enc.set_buffer(2, Some(&b.inner), 0);
        set_bytes(enc, 3, &p);
        enc.dispatch_thread_groups(
            MTLSize::new((n / 1024) as u64, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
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
        if self.skipped("hadamard") {
            return;
        }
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

    /// `y[y_off..] = W x` for one token.
    fn qmv(
        &self,
        enc: &ComputeCommandEncoderRef,
        q: &GpuQuant,
        x: &Buffer,
        y: &Buffer,
        y_off: usize,
    ) {
        if self.skipped("qmv") {
            return;
        }
        let w = &q.lin;
        let p = QmvParams {
            rows: w.rows as u32,
            cols: w.cols as u32,
            group: w.group as u32,
            n: 1,
        };
        let pipe = &self.pipes.qmv[w.ternary as usize + 2 * w.scales_half as usize];
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&w.codes), 0);
        enc.set_buffer(1, Some(&w.scales), 0);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(y), (y_off * 4) as u64);
        set_bytes(enc, 4, &p);
        let rows_per_tg = 2 * QMV_SG;
        enc.dispatch_thread_groups(
            MTLSize::new((w.rows as u64).div_ceil(rows_per_tg), 1, 1),
            MTLSize::new(32 * QMV_SG, 1, 1),
        );
    }

    /// Control projections a|b: packed (rotated input if folded) or dense on the raw input.
    fn proj(&self, enc: &ComputeCommandEncoderRef, p: &GpuProj, y: &Buffer) {
        if self.skipped("proj") {
            return;
        }
        match p {
            GpuProj::Quant(q) => self.qmv(enc, q, self.xin(q), y, 0),
            GpuProj::Dense { w, rows, cols } => {
                let d = Dims {
                    n: 0,
                    rows: *rows as u32,
                    cols: *cols as u32,
                    extra: 0,
                };
                enc.set_compute_pipeline_state(&self.pipes.dense_mv);
                enc.set_buffer(0, Some(w), 0);
                enc.set_buffer(1, Some(&self.bufs.xn), 0);
                enc.set_buffer(2, Some(y), 0);
                set_bytes(enc, 3, &d);
                enc.dispatch_thread_groups(
                    MTLSize::new(*rows as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }
    }

    fn gdn_conv(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &Buffer,
        state: &Buffer,
        qkv: &Buffer,
        out: &Buffer,
    ) {
        if self.skipped("gdn_conv") {
            return;
        }
        #[repr(C)]
        struct P {
            conv_dim: u32,
            ksize: u32,
        }
        let conv_dim = self.cfg.conv_dim();
        let p = P {
            conv_dim: conv_dim as u32,
            ksize: self.cfg.linear_conv_kernel_dim as u32,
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
        if self.skipped("gdn_l2norm") {
            return;
        }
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
        z_off: usize,
    ) {
        if self.skipped("gdn_recurrence") {
            return;
        }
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
        enc.set_buffer(4, Some(&b.proj), (z_off * 4) as u64);
        enc.set_buffer(5, Some(&b.ab), 0);
        enc.set_buffer(6, Some(&b.ab), (hv * 4) as u64);
        enc.set_buffer(7, Some(a_log), 0);
        enc.set_buffer(8, Some(dt_bias), 0);
        enc.set_buffer(9, Some(norm_w), 0);
        enc.set_buffer(10, Some(&b.core), 0);
        set_bytes(enc, 11, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(hv as u64, 1, 1),
            MTLSize::new(4 * cfg.linear_value_head_dim as u64, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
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
        if self.skipped("attn_prep") {
            return;
        }
        #[repr(C)]
        struct P {
            nh: u32,
            nkv: u32,
            hd: u32,
            rhalf: u32,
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
            rhalf: (cfg.rotary_dim() / 2) as u32,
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
        if self.skipped("attn_step") {
            return;
        }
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
    fn bytes(&self, data: &[u8]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            data.len().max(1) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn f32(&self, data: &[f32]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            (data.len() * 4).max(4) as u64,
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

    /// One GPU matrix from `mats` stacked along rows (same width, group, alphabet and
    /// rotation). Scales go up as f16 when every value round-trips exactly.
    fn quant(&self, mats: &[&QuantLinear]) -> Result<GpuQuant, String> {
        self.quant_opt(mats, true)
    }

    /// `allow_half`: false keeps f32 scales (the embedding gather reads them as f32).
    fn quant_opt(&self, mats: &[&QuantLinear], allow_half: bool) -> Result<GpuQuant, String> {
        let first = mats[0];
        let mut codes = Vec::with_capacity(mats.iter().map(|m| m.codes().len()).sum());
        let mut scales = Vec::with_capacity(mats.iter().map(|m| m.scales().len()).sum());
        for m in mats {
            if m.cols != first.cols
                || m.group != first.group
                || m.is_ternary() != first.is_ternary()
                || m.hadamard() != first.hadamard()
            {
                return Err("cannot stack matrices with different layouts".into());
            }
            codes.extend_from_slice(m.codes());
            scales.extend_from_slice(m.scales());
        }
        let half: Option<Vec<u16>> = scales
            .iter()
            .map(|&s| {
                let h = f16_bits(s);
                (f16_to_f32(h) == s).then_some(h)
            })
            .collect();
        let force_f32 = !allow_half || std::env::var_os("BONSAI_GPU_F32_SCALES").is_some();
        let (scales_buf, scales_half) = match half {
            Some(h) if !force_f32 => {
                let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
                (self.bytes(&bytes), true)
            }
            _ => (self.f32(&scales), false),
        };
        let lin = GpuLinear {
            codes: self.bytes(&codes),
            scales: scales_buf,
            scales_half,
            rows: mats.iter().map(|m| m.rows).sum(),
            cols: first.cols,
            group: first.group,
            ternary: first.is_ternary(),
        };
        let signs = match first.hadamard() {
            None => None,
            Some(h) if h.block == 1024 => Some(self.f32(&h.signs)),
            Some(h) => return Err(format!("Hadamard block {} unsupported (1024)", h.block)),
        };
        Ok(GpuQuant { lin, signs })
    }

    /// The two GDN control projections stacked (a then b).
    fn proj(&self, a: &Proj, b: &Proj) -> Result<GpuProj, String> {
        Ok(match (a, b) {
            (Proj::Quant(qa), Proj::Quant(qb)) => GpuProj::Quant(self.quant(&[qa, qb])?),
            (Proj::Dense(wa), Proj::Dense(wb)) => {
                if wa.ncols() != wb.ncols() {
                    return Err("control projections differ in width".into());
                }
                let mut w = wa.as_standard_layout().as_slice().unwrap().to_vec();
                w.extend_from_slice(wb.as_standard_layout().as_slice().unwrap());
                GpuProj::Dense {
                    w: self.f32(&w),
                    rows: wa.nrows() + wb.nrows(),
                    cols: wa.ncols(),
                }
            }
            _ => return Err("mixed packed/dense control projections".into()),
        })
    }
}

/// IEEE half bits of `x`, round-to-nearest-even.
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | (((mant != 0) as u16) << 9);
    }
    let e = exp - 112;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let (m, e) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        ((mant | 0x80_0000) >> (1 - e), 0u32)
    } else {
        (mant, e as u32)
    };
    let lsb = (m >> 13) & 1;
    let rem = m & 0x1fff;
    let rounded = (m >> 13) + (rem > 0x1000 || (rem == 0x1000 && lsb == 1)) as u32;
    sign | ((e << 10) + rounded) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let (mut e2, mut m2) = (113u32, m);
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_covers_scales() {
        for &x in &[
            0.0f32,
            1.0,
            -2.5,
            6.1035156e-5,
            5.9604645e-8,
            0.0012207031,
            65504.0,
        ] {
            assert_eq!(f16_to_f32(f16_bits(x)), x, "{x}");
        }
        // Not representable: the round trip differs, so the uploader falls back to f32.
        assert_ne!(f16_to_f32(f16_bits(0.1)), 0.1);
        assert_eq!(f16_bits(0.1), 0x2e66);
    }
}
