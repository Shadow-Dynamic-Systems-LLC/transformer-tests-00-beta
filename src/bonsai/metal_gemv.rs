//! M1 of the Metal path: quantised matvec over the packed-code layout on the GPU, with
//! per-call synchronisation (parity and per-kernel throughput; M2 batches a whole token).
//!
//! One simdgroup (32 lanes) per output row; lanes stride over 16-byte code blocks (64 ternary
//! / 128 binary weights), expand codes exactly as the CPU kernels do, and accumulate
//! `scale[g] * Σ t·x` per lane before a `simd_sum`. Activations are f32 in device memory
//! (shared by every simdgroup, so they stay cache-resident). Up to 4 tokens per call.

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use super::QuantLinear;

/// Quantised matvec kernels; `metal_decode` compiles them into its own library too.
pub(super) const QMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params { uint rows; uint cols; uint group; uint n; };

// One simdgroup per row. Lanes stride over 16-byte code blocks; each byte expands through
// a table (buffer 5) to float4 (ternary: 4 weights) or 2×float4 (binary: 8 weights) and is
// dotted against float4 activations; per-lane `scale * blockdot` accumulates, then simd_sum.
// R rows per simdgroup share every activation load (x traffic per row drops R×).
template <uint N, bool TERNARY, uint R>
void qmv_body(device const uchar* codes, device const float* scales, device const float* x,
              device float* y, constant Params& p, uint row0, uint lane) {
    const uint wpb = TERNARY ? 64 : 128;           // weights per 16-byte block
    const uint bytes_per_row = p.cols / (TERNARY ? 4 : 8);
    const uint blocks = p.cols / wpb;
    const uint bpg = p.group / wpb;
    const uint groups = p.cols / p.group;
    device const float4* x4 = (device const float4*)x;
    const uint cols4 = p.cols / 4;
    const uint4 sh_lo = uint4(0, 2, 4, 6);
    const uint4 sh_b0 = uint4(0, 1, 2, 3);
    const uint4 sh_b1 = uint4(4, 5, 6, 7);
    float acc[R][N];
    for (uint r = 0; r < R; r++) for (uint j = 0; j < N; j++) acc[r][j] = 0.f;
    for (uint b = lane; b < blocks; b += 32) {
        uint4 w[R];
        float s[R];
        for (uint r = 0; r < R; r++) {
            const uint row = min(row0 + r, p.rows - 1);   // clamp: duplicate work, no OOB
            w[r] = ((device const uint4*)(codes + row * bytes_per_row))[b];
            s[r] = scales[row * groups + b / bpg];
        }
        float d[R][N];
        for (uint r = 0; r < R; r++) for (uint j = 0; j < N; j++) d[r][j] = 0.f;
        uint c4 = b * (wpb / 4);
        for (uint q = 0; q < 4; q++) {
            for (uint k = 0; k < 4; k++) {
                if (TERNARY) {
                    float4 xv[N];
                    for (uint j = 0; j < N; j++) xv[j] = x4[j * cols4 + c4];
                    for (uint r = 0; r < R; r++) {
                        const uint byte = (w[r][q] >> (8 * k)) & 0xFFu;
                        const float4 t = float4((uint4(byte) >> sh_lo) & 3u) - 1.f;
                        for (uint j = 0; j < N; j++) d[r][j] += dot(t, xv[j]);
                    }
                    c4 += 1;
                } else {
                    float4 xv0[N], xv1[N];
                    for (uint j = 0; j < N; j++) { xv0[j] = x4[j * cols4 + c4]; xv1[j] = x4[j * cols4 + c4 + 1]; }
                    for (uint r = 0; r < R; r++) {
                        const uint byte = (w[r][q] >> (8 * k)) & 0xFFu;
                        const float4 t0 = float4((uint4(byte) >> sh_b0) & 1u) * 2.f - 1.f;
                        const float4 t1 = float4((uint4(byte) >> sh_b1) & 1u) * 2.f - 1.f;
                        for (uint j = 0; j < N; j++) d[r][j] += dot(t0, xv0[j]) + dot(t1, xv1[j]);
                    }
                    c4 += 2;
                }
            }
        }
        for (uint r = 0; r < R; r++) for (uint j = 0; j < N; j++) acc[r][j] += s[r] * d[r][j];
    }
    for (uint r = 0; r < R; r++) {
        const uint row = row0 + r;
        for (uint j = 0; j < N; j++) {
            const float v = simd_sum(acc[r][j]);
            if (lane == 0 && row < p.rows) y[j * p.rows + row] = v;
        }
    }
}

#define QMV(NAME, N, T, R)                                                                \
kernel void NAME(device const uchar* codes [[buffer(0)]],                                 \
                 device const float* scales [[buffer(1)]],                                \
                 device const float* x [[buffer(2)]],                                     \
                 device float* y [[buffer(3)]],                                           \
                 constant Params& p [[buffer(4)]],                                        \
                 uint tg [[threadgroup_position_in_grid]],                                \
                 uint lane [[thread_index_in_simdgroup]],                                 \
                 uint sg [[simdgroup_index_in_threadgroup]],                              \
                 uint sgs [[simdgroups_per_threadgroup]]) {                               \
    const uint row0 = (tg * sgs + sg) * R;                                                \
    if (row0 >= p.rows) return;                                                           \
    qmv_body<N, T, R>(codes, scales, x, y, p, row0, lane);                                \
}
QMV(qmv_ternary_1, 1, true, 4)
QMV(qmv_ternary_2, 2, true, 4)
QMV(qmv_ternary_3, 3, true, 4)
QMV(qmv_ternary_4, 4, true, 4)
QMV(qmv_binary_1, 1, false, 4)
QMV(qmv_binary_2, 2, false, 4)
QMV(qmv_binary_3, 3, false, 4)
QMV(qmv_binary_4, 4, false, 4)
// Two rows per simdgroup, 16 lanes each: 1024-column multiples give every lane the same
// number of 16-byte blocks (80 blocks of a 5120-wide row split 32 ways leave half the lanes
// idle on the last pass). Reduction by xor-shuffles inside each 16-lane half. Scales may be
// half (S) when every value round-trips; the arithmetic is float either way.
template <bool TERNARY, typename S>
void qmv16_body(device const uchar* codes, device const S* scales, device const float* x,
                device float* y, constant Params& p, uint row, uint l) {
    const uint wpb = TERNARY ? 64 : 128;
    const uint bytes_per_row = p.cols / (TERNARY ? 4 : 8);
    const uint blocks = p.cols / wpb;
    const uint bpg = p.group / wpb;
    const uint groups = p.cols / p.group;
    device const float4* x4 = (device const float4*)x;
    const uint4 sh_lo = uint4(0, 2, 4, 6);
    const uint4 sh_b0 = uint4(0, 1, 2, 3);
    const uint4 sh_b1 = uint4(4, 5, 6, 7);
    const uint r = min(row, p.rows - 1);
    device const uint4* wrow = (device const uint4*)(codes + r * bytes_per_row);
    float acc = 0.f;
    for (uint b = l; b < blocks; b += 16) {
        const uint4 w = wrow[b];
        const float s = float(scales[r * groups + b / bpg]);
        float d = 0.f;
        uint c4 = b * (wpb / 4);
        for (uint q = 0; q < 4; q++) {
            for (uint k = 0; k < 4; k++) {
                const uint byte = (w[q] >> (8 * k)) & 0xFFu;
                if (TERNARY) {
                    const float4 t = float4((uint4(byte) >> sh_lo) & 3u) - 1.f;
                    d += dot(t, x4[c4]);
                    c4 += 1;
                } else {
                    const float4 t0 = float4((uint4(byte) >> sh_b0) & 1u) * 2.f - 1.f;
                    const float4 t1 = float4((uint4(byte) >> sh_b1) & 1u) * 2.f - 1.f;
                    d += dot(t0, x4[c4]) + dot(t1, x4[c4 + 1]);
                    c4 += 2;
                }
            }
        }
        acc += s * d;
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (l == 0 && row < p.rows) y[row] = acc;
}

#define QMV16(NAME, T, S)                                                                 \
kernel void NAME(device const uchar* codes [[buffer(0)]],                                 \
                 device const S* scales [[buffer(1)]],                                    \
                 device const float* x [[buffer(2)]],                                     \
                 device float* y [[buffer(3)]],                                           \
                 constant Params& p [[buffer(4)]],                                        \
                 uint tg [[threadgroup_position_in_grid]],                                \
                 uint lane [[thread_index_in_simdgroup]],                                 \
                 uint sg [[simdgroup_index_in_threadgroup]],                              \
                 uint sgs [[simdgroups_per_threadgroup]]) {                               \
    const uint row = (tg * sgs + sg) * 2 + lane / 16;                                     \
    qmv16_body<T, S>(codes, scales, x, y, p, row, lane % 16);                             \
}
QMV16(qmv16_ternary, true, float)
QMV16(qmv16_binary, false, float)
QMV16(qmv16_ternary_h, true, half)
QMV16(qmv16_binary_h, false, half)
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    cols: u32,
    group: u32,
    n: u32,
}

pub struct MetalCtx {
    device: Device,
    queue: CommandQueue,
    /// Pipelines indexed by token count − 1.
    ternary: [ComputePipelineState; 4],
    binary: [ComputePipelineState; 4],
}

impl MetalCtx {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        let lib = device
            .new_library_with_source(QMV_SOURCE, &CompileOptions::new())
            .map_err(|e| format!("metal compile: {e}"))?;
        let pipeline = |name: &str| {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("{name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{name}: {e}"))
        };
        Ok(Self {
            ternary: [
                pipeline("qmv_ternary_1")?,
                pipeline("qmv_ternary_2")?,
                pipeline("qmv_ternary_3")?,
                pipeline("qmv_ternary_4")?,
            ],
            binary: [
                pipeline("qmv_binary_1")?,
                pipeline("qmv_binary_2")?,
                pipeline("qmv_binary_3")?,
                pipeline("qmv_binary_4")?,
            ],
            queue: device.new_command_queue(),
            device,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Copy a `QuantLinear`'s codes and scales into shared-storage buffers.
    pub fn upload(&self, q: &QuantLinear) -> GpuLinear {
        let codes = self.device.new_buffer_with_data(
            q.codes().as_ptr() as *const _,
            q.codes().len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let scales = self.device.new_buffer_with_data(
            q.scales().as_ptr() as *const _,
            (q.scales().len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        GpuLinear {
            codes,
            scales,
            scales_half: false,
            rows: q.rows,
            cols: q.cols,
            group: q.group,
            ternary: q.is_ternary(),
        }
    }

    /// `y[j, r] = Σ_c W[r, c] x[j, c]` for `n ≤ 4` token rows of `x` (`n * cols` floats),
    /// synchronously. `reps` dispatches the same matvec that many times in one command
    /// buffer (for throughput measurement); the result is the same.
    pub fn matvec(&self, w: &GpuLinear, x: &[f32], n: usize, reps: usize) -> Vec<f32> {
        assert!((1..=4).contains(&n) && x.len() == n * w.cols);
        let xb = self.device.new_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let yb = self.device.new_buffer(
            (n * w.rows * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let params = Params {
            rows: w.rows as u32,
            cols: w.cols as u32,
            group: w.group as u32,
            n: n as u32,
        };
        let pipeline = if w.ternary {
            &self.ternary[n - 1]
        } else {
            &self.binary[n - 1]
        };
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&w.codes), 0);
        enc.set_buffer(1, Some(&w.scales), 0);
        enc.set_buffer(2, Some(&xb), 0);
        enc.set_buffer(3, Some(&yb), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<Params>() as u64,
            &params as *const Params as *const _,
        );
        // 4 simdgroups × 4 rows each per threadgroup of 128 threads.
        let rows_per_tg = 16u64;
        let tgs = MTLSize::new((w.rows as u64).div_ceil(rows_per_tg), 1, 1);
        let tg = MTLSize::new(32 * rows_per_tg, 1, 1);
        for _ in 0..reps.max(1) {
            enc.dispatch_thread_groups(tgs, tg);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        // SAFETY: shared-storage buffer of n*rows f32 written by the kernel.
        unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, n * w.rows).to_vec() }
    }
}

pub struct GpuLinear {
    pub(super) codes: Buffer,
    /// f32, or f16 bits when `scales_half`.
    pub(super) scales: Buffer,
    pub(super) scales_half: bool,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    pub ternary: bool,
}

impl GpuLinear {
    /// Bytes read per matvec (codes + scales).
    pub fn weight_bytes(&self) -> usize {
        self.codes.length() as usize + self.scales.length() as usize
    }
}
