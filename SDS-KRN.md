Below is the final document in the initial trio.

# ============================================================

# **SDS-KRN — Low-Bit Kernels & Packed Operations Specification**

**Shadow Dynamic Systems — RFC SDS-KRN/1.0**
**Status:** Draft
**Category:** Standards Track
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Scope
3. Terminology
4. Requirements Overview
5. Bit-Plane Decomposition
6. Bit-Packed Tensor Representation
7. Lookup-Table GEMM (LUT-GEMM)
8. Mixed-Precision GEMM
9. Accumulation Width Requirements
10. SIMD and Tensor-Core Considerations
11. Kernel Correctness Requirements
12. Security Considerations
13. Informative Notes

---

# **1. Status of This Memo**

This document defines the **normative mathematical specification** for low-bit kernel operations and packed-tensor computation used in Shadow Dynamic Systems (SDS) transformer runtimes.

It contains **no code**, **no implementation identifiers**, **no kernel names**, and **no references to external repositories**.

Normative requirements follow RFC 2119 / BCP 14.

---

# **2. Scope**

This RFC specifies:

* Bit-plane decomposition
* Bit-packed tensor formats
* Lookup-table-based GEMM algorithms
* Mixed-precision GEMM
* Accumulation widths
* SIMD and tensor-core neutrality
* Correctness requirements

This RFC does **not** specify:

* Attention quantization (see **SDS-ATTN**)
* Scaling or quantization operators (see **SDS-QNT**)
* Training procedures

---

# **3. Terminology**

* **Element Bits (n)**: Number of bits used to represent each quantized element.
* **Bit-Plane**: A binary mask corresponding to one significance bit across a tensor.
* **Pack Operator**: Function mapping a small group of quantized elements into a compact integer representation.
* **LUT**: Lookup table storing partial sums for packed low-bit weights.
* **GEMM**: General matrix multiplication.
* **SIMD/Tensor Core**: Hardware vectorization units; this spec is agnostic to their presence.

---

# **4. Requirements Overview**

An SDS-compliant low-bit inference engine **MUST** support:

* Uniform quantized tensor operations
* Representation of low-bit tensors in packed formats
* GEMM operations using lookup tables **OR** bit-plane arithmetic
* Consistent accumulation with minimum 32-bit precision
* Deterministic reconstruction of quantized GEMM outputs

An implementation MAY optimize kernels for particular hardware, provided normative math is preserved.

---

# **5. Bit-Plane Decomposition (Normative)**

Given a quantized tensor (Z^{(q)}) represented with (n) bits per element:

[
Z^{(q)} = \sum_{k=0}^{n-1} 2^k Z^{(q,k)}
]

Where:

* (Z^{(q,k)}) is a binary tensor with values in ({0,1}).
* Sign bit, if present, MUST be handled consistently with chosen quantization scheme.

**Requirements:**

1. Implementations **MUST** support per-bit-plane decomposition for GEMM.
2. Implementations **MAY** compute GEMM as a sum of binary GEMMs.
3. Reconstruction MUST satisfy the above identity exactly.

---

# **6. Bit-Packed Tensor Representation (Normative)**

Let each element be represented with (n) bits.
Let a pack group consist of (g) elements.

The **pack operator** MUST be a bijection:

[
\operatorname{pack}: {-Q_{\max},\dots,+Q_{\max}}^g \to {0,\dots,R-1}
]

Where:

* (R = 2^{ng}) if symmetric mapping is used
* Any bijection preserving uniqueness is valid

The pack operator MUST satisfy:

1. **Determinism:** Same input → same packed value.
2. **Invertibility:** (\operatorname{unpack}(\operatorname{pack}(\mathbf{z})) = \mathbf{z}).
3. **Dimension Preservation:** Unpacked tensor MUST match original shape.

### Informative:

* For n=2 bits and g=4 elements, R = 16.
* For n=4 bits and g=2 elements, R = 256.

This spec does **not** enforce any specific packing pattern.

---

# **7. Lookup-Table GEMM (LUT-GEMM)**

LUT-GEMM is a mathematically defined method for accelerating low-bit GEMM via precomputed partial sums.

## **7.1 LUT Construction**

Given:

* Activation group (A_G = (a_1, \dots, a_g))
* Quantized weight group (W_G = (w_1,\dots,w_g))

Define an index:

[
k = \operatorname{pack}(W_G)
]

Define lookup table:

[
\text{LUT}[k] = \sum_{j=1}^g w_j a_j
]

**Requirements:**

1. LUT MUST be computed exactly from activation values and unpacked weight values.
2. Each GEMM output element MUST equal the sum of LUT lookups over all groups.

---

## **7.2 GEMM Computation**

Let C be the GEMM output:

[
C_i = \sum_{\text{groups }G} \text{LUT}\bigl(\operatorname{pack}(W_G)\bigr)
]

Requirements:

* GEMM MUST preserve this decomposition exactly.
* SIMD or other optimizations MUST preserve semantic equivalence.
* All integer accumulations MUST occur in width ≥ 32 bits.

---

# **8. Mixed-Precision GEMM (Normative)**

For quantized A and B:

[
C \approx (A^{(q)} B^{(q)}) \cdot (s_A s_B)
]

Let:

* (A^{(q)}) and (B^{(q)}) be integer matrices
* (s_A, s_B) be real-valued scales

Normative requirements:

1. Integer GEMM MUST be exact over the quantized operands.
2. Final multiplication by (s_A s_B) MUST produce the reconstruction.
3. Integer accumulation MUST be ≥ 32 bits to avoid overflow.
4. No fused operations may violate equivalence of the above equation.

---

# **9. Accumulation Width Requirements**

Accumulation MUST use:

* 32-bit integer accumulators **at minimum**
* 64-bit integer accumulators SHOULD be used when:

  * n ≥ 4 bits
  * group size g ≥ 8
  * sequence lengths exceed 2048

Floating-point accumulation MUST use at least FP16 precision after quantized integer accumulation.

---

# **10. SIMD and Tensor-Core Considerations**

This specification is hardware-neutral.

### **10.1 SIMD Requirements**

If SIMD is used, implementations:

* MUST preserve grouping semantics
* MUST NOT reorder pack groups in a way that changes numerical results
* MUST enforce deterministic accumulation order at the group level

### **10.2 Tensor-Core Requirements**

If tensor-core-like operations are used:

* Each bit-plane GEMM MUST be representable as a binary or low-bit matrix multiplication
* Scaling and reconstruction MUST follow Section 8 exactly
* No shortcuts MAY alter reconstruction identity

---

# **11. Kernel Correctness Requirements**

An SDS-compliant kernel MUST satisfy:

### **11.1 Exact Decomposition**

[
A^{(q)} B^{(q)} = \sum_{k=0}^{n-1} 2^k \left(A^{(q,k)} B^{(q,k)}\right)
]

### **11.2 LUT Equivalence**

For any LUT-based kernel:

[
C = \sum_G \text{LUT}\bigl(\operatorname{pack}(W_G)\bigr)
]

MUST equal:

[
C = A^{(q)} B^{(q)}
]

up to bit-exact equivalence before scaling.

### **11.3 Reconstruction Correctness**

[
\hat{C} = C \cdot (s_A s_B)
]

MUST match the reconstructed result from direct quantization.

### **11.4 Determinism**

Identical inputs MUST produce identical outputs bit-for-bit.

---

# **12. Security Considerations**

Low-bit kernels introduce no special security issues beyond integer overflow risks.
Implementations SHOULD validate:

* Group metadata
* Scale consistency
* No mixing of incompatible bit-widths

---

# **13. Informative Notes**

* LUT-GEMM reduces multiplications to indexed additions.
* Bit-plane GEMM generalizes binary matmul to multi-bit operands.
* Packing patterns can drastically influence SIMD efficiency.
* Accumulator width is the primary safeguard against catastrophic error.
* SDS-KRN is intentionally hardware-agnostic to preserve portability and auditability.

---

# **End of SDS-KRN/1.0**

---

# **Appendix A: Implementation Status**

## **A.1 Current Implementation (sds_quantization v0.1.0)**

The Rust implementation provides:

| Component | Status | Notes |
|-----------|--------|-------|
| **Scalar kernels** | Complete | Reference implementations for all operations |
| **x86 AVX2 kernels** | Complete | 256-bit SIMD (8x f32/i32 parallelism) |
| **x86 SSE4.1 kernels** | Stubbed | Falls back to scalar |
| **ARM NEON kernels** | **Delayed** | See A.3 |
| **Runtime dispatch** | Complete | Cached CPU feature detection |

## **A.2 Benchmark Results (AVX2 vs Scalar)**

Measured on x86-64 with AVX2 support:

| Kernel | Size | Scalar | AVX2 | Speedup |
|--------|------|--------|------|---------|
| quantize_f32_to_i32 | 256 | 611ns | 18.5ns | **33x** |
| quantize_f32_to_i32 | 4096 | 10.7µs | 264ns | **40x** |
| quantize_f32_to_i32 | 16384 | 40µs | 1.2µs | **34x** |
| max_abs_f32 | 64 | 12.2ns | 2.8ns | **4.3x** |
| max_abs_f32 | 1024 | 150ns | 37ns | **4.1x** |
| max_abs_f32 | 16384 | 2.44µs | 889ns | **2.7x** |
| dot_i32 | 64 | 10.1ns | 4.4ns | **2.3x** |
| dot_i32 | 256 | 36ns | 12ns | **3.0x** |
| dot_i32 | 1024 | 139ns | 42ns | **3.3x** |
| gemv_i32 | 768x768 | 600µs | 468µs | **1.3x** |
| attention_qk_scores | seq128 | 181µs | 101µs | **1.8x** |
| attention_qk_scores | seq512 | 2.9ms | 1.6ms | **1.9x** |

**Key findings:**
- Quantization sees massive (33-40x) speedup from vectorized scale/clamp
- Dot products achieve 2.3-3.4x speedup consistently
- GEMV is memory-bound at large sizes, limiting SIMD benefit
- Realistic attention workloads see 1.8-1.9x improvement

## **A.3 ARM NEON Support (Delayed)**

**Status:** Delayed until deployment requirement

ARM NEON implementation is architecturally planned but not yet implemented:

```
src/kernels/
├── arm/           # Future: ARM-specific implementations
│   ├── mod.rs
│   ├── detect.rs  # ARM feature detection (NEON, SVE, SME)
│   └── neon.rs    # NEON implementations (128-bit, 4x f32)
```

**Rationale for delay:**
1. Current deployment targets are x86-64 servers
2. No Apple Silicon or ARM server hardware available for testing
3. AVX2 provides sufficient performance for current workloads
4. ARM port can be added without API changes (same trait interface)

**When to implement:**
- Deployment to ARM-based cloud (Graviton, Ampere)
- Apple Silicon Mac support requirement
- Mobile/edge inference requirement

**Implementation notes for future:**
- NEON provides 128-bit vectors (4x f32, 4x i32)
- Use `#[target_feature(enable = "neon")]` on aarch64
- Runtime detection via `std::arch::is_aarch64_feature_detected!`
- Same trait interface as x86 kernels (MaxAbsReduce, DotProductI32, etc.)

---

If you want, I can now produce:

* **SDS-QAT** — Quantization-Aware Training
* **SDS-CAL** — Calibration + Correctness Models
* **SDS-ARCH** — Full Transformer Quantization Map & Integration

Or we can expand the SDS-QNT/ATTN/KRN trio into a composite bundle.

Just say the word.

