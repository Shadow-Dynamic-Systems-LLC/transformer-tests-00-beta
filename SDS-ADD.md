Below is the unified addendum, clean-room, RFC-style, covering precision semantics, binary/ternary math, model format, runtime behavior, and error semantics.

# ============================================================

# **SDS-ADD — Unified Addendum for Precision, Runtime, Format & Error Semantics**

**Shadow Dynamic Systems — RFC SDS-ADD/1.0**
**Status:** Draft
**Category:** Standards Track Addendum
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Purpose and Scope
3. Terminology
4. Precision Semantics
5. Binary & Ternary Addendum
6. Model Format Constraints
7. Runtime Execution Semantics
8. Error Propagation & Numerical Safety
9. Cross-Specification Integration
10. Security Considerations
11. Informative Notes

---

# **1. Status of This Memo**

This Addendum supplements the SDS RFC suite:

* SDS-QNT
* SDS-ATTN
* SDS-KRN
* SDS-QAT
* SDS-CAL
* SDS-ARCH

It consolidates all subsidiary details that would otherwise fragment across documents.
It contains only mathematical and structural requirements, with no source code or references.

---

# **2. Purpose and Scope**

SDS-ADD defines:

* Precision domains (INT, FP, ternary)
* Rounding & saturation rules
* Ternary/binary arithmetic semantics
* Quantized model format invariants
* Runtime tensor conversion rules
* Transformer-wide error propagation constraints
* Safety envelopes for low-bit operation

It does **not** override normative rules in the other SDS documents; it provides additional structure where ambiguity would otherwise exist.

---

# **3. Terminology**

* **Numeric Domain**: Set of representable numbers under a precision format.
* **Saturation**: Clamping values to representable limits.
* **Conformance**: Behavior adhering to all normative SDS RFCs.
* **Conversion Barrier**: A boundary where tensors change precision domain.
* **Accumulator Domain**: Precision used for MatMul accumulation.
* **Quantized Tensor Container (QTC)**: A structured object storing quantized data + metadata.

---

# **3.1 Mathematical Notation Standards**

Throughout all SDS specifications, the following notation conventions MUST be observed:

* **Mathematical operators** (e.g., round, clip, sat, percentile, max, min) MUST be formatted using `\operatorname{}` in LaTeX contexts
* **Set notation** MUST use escaped braces: `\{` and `\}`
* **Case statements** MUST use double-backslash `\\` for line breaks in `\begin{cases}` environments
* **Numeric ranges** MUST use consistent formatting without extraneous punctuation

These conventions ensure proper rendering across LaTeX processors and maintain mathematical rigor.

---

# ============================================================

# **4. Precision Semantics (SDS-PREC)**

# ============================================================

## **4.1 Fixed-Point Domains**

### **4.1.1 Representable Sets**

Let (k) denote bit-width.

### **INT1**

[
\{-1, +1\}
]

### **INT2**

[
\{-2, -1, 0, 1\}
]

### **INT3**

[
[-4, +3]
]

### **INT4**

[
[-8, +7]
]

### **INT8**

[
[-128, +127]
]

These MUST be symmetric unless zero-point is explicitly defined.

### **Zero-point rules**

* SDS-compliant systems SHOULD use **symmetric** quantization.
* Zero-points MAY be used, but MUST be explicitly encoded in QTC metadata.

---

## **4.2 Floating-Point Domains**

Supported:

* FP32
* FP16
* BF16
* FP8 (optional; MUST specify E4M3 or E5M2 variant)

Floating-point MUST be used for:

* Layer Norm
* Softmax
* Nonlinearities
* Loss computation (QAT)

---

## **4.3 Rounding Modes**

Implementations MUST support:

* **Round-to-nearest-even** (default)
* **Stochastic rounding** (optional)
* **Round-toward-zero** (fallback mode)

The rounding mode MUST be:

* Globally declared
* Consistent through calibration & inference
* Encoded in exported metadata

---

## **4.4 Saturation Rules**

Given a fixed-point domain ([Q_{\min}, Q_{\max}]):

[
\operatorname{sat}(x) =
\begin{cases}
Q_{\min} & x < Q_{\min} \\
Q_{\max} & x > Q_{\max} \\
x        & \text{otherwise}
\end{cases}
]

Saturation MUST occur **post-rounding**.

---

## **4.5 Accumulator Precision**

All MatMul operations MUST accumulate in:

* INT32 or
* FP32

depending on operator type.

Implementations MUST NOT accumulate in INT16 or INT8.

---

# ============================================================

# **5. Binary & Ternary Addendum (SDS-BIN)**

# ============================================================

This section defines strictly mathematical behavior of ultralow-bit domains.

---

## **5.1 Ternary Domain**

A ternary value ( t \in \{-1, 0, +1\} ).

### **5.1.1 Bitplane Encoding**

Logical representation MAY be expressed as:

* **Mask bit**: (m = 1) if (t \neq 0), else 0
* **Sign bit**: (s = 1) if (t = +1), (s = 0) if (t = -1)

Reconstruction:

[
t = m \cdot (2s - 1)
]

This is purely logical, not implementation-bound.

---

## **5.2 Ternary Dot Product Safety**

For ternary vectors (x, w \in \{-1,0,+1\}^d):

[
x \cdot w = \sum_{i=1}^{d} x_i w_i
]

This MUST fit within INT32 for all allowable d.
Given the maximum magnitude:

[
|x \cdot w| \le d
]

INT32 provides ample headroom for all practical d.

---

## **5.3 Binary Domain**

Binary signed domain is:

[
b \in \{-1, +1\}
]

Binary MatMul is equivalent to XNOR-popcount arithmetic in optimized kernels but **mathematically defined** as:

[
b_1 b_2 \in \{-1, +1\}
]

No kernel-specific semantics appear here.

---

## **5.4 Mixed Ternary + INT-k Accumulation**

When combining ternary weights with INT4 activations:

Activation domain:

[
a \in [-8, 7]
]

Dot product:

[
| \sum t_i a_i | \le 8d
]

INT32 is guaranteed safe for all d ≤ 2^27.

---

# ============================================================

# **6. Model Format Constraints (SDS-FMT)**

# ============================================================

This section defines structural requirements for serialized quantized models.

---

## **6.1 Quantized Tensor Container (QTC)**

A QTC MUST contain:

* **Quantized data** (opaque byte array)
* **Bit-width**
* **Signed/unsigned flag**
* **Zero-point** (optional)
* **Scale parameters**
* **Granularity** (tensor/channel/group/token)
* **Group size**
* **Rounding mode**
* **Saturation policy**
* **Endian specification**
* **Precision domain identifiers**
* **Version header**

No external references or code-specific identifiers are allowed.

---

## **6.2 Deterministic Serialization**

Serialization MUST:

* Use canonical ordering
* Produce identical output across platforms
* Never depend on runtime memory layout
* Include a version hash that is not tied to source code

---

## **6.3 FP Tensors**

All FP tensors MUST declare:

* Precision
* Endian
* Dimensionality

---

## **6.4 Metadata Cross-Validation**

Upon loading, the runtime MUST:

* Verify compatibility of all QTCs
* Reject bit-width mismatches
* Reject unknown quantization families
* Validate granularity consistency

---

# ============================================================

# **7. Runtime Execution Semantics (SDS-RNT)**

# ============================================================

Defines how precision boundaries are enforced during execution.

---

## **7.1 Execution Pipeline**

The runtime MUST:

1. Load tensors + metadata
2. Construct quantizers
3. Validate all conversion barriers
4. Perform operations using kernels defined in SDS-KRN
5. Maintain FP zones for softmax, norms, nonlinearities
6. Ensure INT/FP promotions are explicit and deterministic

---

## **7.2 Conversion Barrier Rules**

FP → INT transitions MUST apply:

* Scale
* Rounding
* Saturation

INT → FP transitions MUST apply:

* Dequantization (multiplying by scale)
* No rounding

Zero-points MUST be applied if present.

---

## **7.3 KV-Cache Runtime Rules**

KV-cache entries MUST:

* Maintain the same scale across time steps
* Store quantized or FP values consistently
* Not change precision mid-generation

Quantized KV-cache MUST obey SDS-CAL.

---

## **7.4 Kernel Dispatch Requirements**

Runtime MUST select kernel paths based on:

* Bit-width
* Operand granularity
* Hardware capability vector (declared in metadata)

A fallback FP kernel MUST always exist.

---

# ============================================================

# **8. Error Propagation & Numerical Safety**

# ============================================================

This section defines the mathematical constraints needed for safe low-bit operation.

---

## **8.1 Local Error Bound**

For any quantization step:

[
\epsilon_{\text{local}} \le \frac{1}{2}s_j
]

---

## **8.2 Layer-Wise Error Bound**

For residual blocks:

[
\epsilon_{\text{block}} \le \epsilon_{\text{local}} + \epsilon_{\text{prev}}
]

Residual FP pathways mitigate compounding error.

---

## **8.3 Attention Stability Constraint**

### **8.3.1 Definitions**

For a single attention head with head dimension (d):

* Full-precision inputs: (Q, K \in \mathbb{R}^{L \times d})
* Per-tensor ranges:
  * (R_Q = \max |Q|)
  * (R_K = \max |K|)
* k-bit symmetric uniform quantization:

[
s_Q = \frac{R_Q}{2^{k-1}-1},\quad
s_K = \frac{R_K}{2^{k-1}-1}
]

Quantization error per component (round-to-nearest):

[
|e_Q| \le \frac{s_Q}{2},\quad
|e_K| \le \frac{s_K}{2}
]

Full-precision and quantized attention scores (pre-softmax):

[
S_{ij} = \frac{Q_i \cdot K_j}{\sqrt{d}},\quad
\hat{S}_{ij} = \frac{\hat{Q}_i \cdot \hat{K}_j}{\sqrt{d}}
]

with (\hat{Q} = Q + e_Q), (\hat{K} = K + e_K).

Define maximum score error:

[
\delta_{\text{attn}} = \max_{i,j} | \hat{S}_{ij} - S_{ij} |
]

### **8.3.2 Explicit Error Bound**

The maximum absolute pre-softmax attention score error MUST satisfy:

[
\boxed{
\delta_{\text{attn}} \;\le\; \sqrt{d}\, R_Q R_K \left[
\frac{2}{2^k - 2} + \frac{1}{(2^k - 2)^2}
\right]
}
]

This bound is **scale-factor dependent** through (R_Q) and (R_K).

Equivalently, expressed directly in terms of scales:

[
\delta_{\text{attn}} \;\le\; \sqrt{d}\, \left(
R_K \frac{s_Q}{2} + R_Q \frac{s_K}{2} + \frac{s_Q s_K}{4}
\right)
]

### **8.3.3 Requirements**

* Implementations MUST validate that (\delta_{\text{attn}} \le \varepsilon_{\text{attn}}), where (\varepsilon_{\text{attn}}) is the per-head error budget
* Error budget (\varepsilon_{\text{attn}}) MUST be defined in terms of global perplexity/accuracy requirements
* Stability MUST be validated using SDS-CAL

---

## **8.4 FFN Stability Constraint**

Given FFN structure:

[
\text{FFN}(x) = W_2 \sigma(W_1 x)
]

Quantized FFN MUST satisfy:

[
|\hat{y} - y|*2 \le \epsilon*{\text{ffn}}
]

Bound MUST propagate under SDS-QNT scaling rules.

---

## **8.5 Global Error Envelope**

Transformer output deviation MUST satisfy:

[
|\hat{H}_L - H_L|*2 \le \epsilon*{\text{global}}
]

Where L is final layer.
ε_global MUST be tracked during QAT or calibration validation.

---

# ============================================================

# **9. Cross-Specification Integration**

# ============================================================

This document depends on:

* SDS-QNT for scaling math
* SDS-ATTN for attention rules
* SDS-KRN for kernel domain dispatch
* SDS-QAT for training-time rules
* SDS-CAL for calibration metadata
* SDS-ARCH for transformer-level flow

Implementations MUST satisfy all dependencies.

---

# ============================================================

# **10. Security Considerations**

# ============================================================

* Invalid metadata can destabilize inference
* Out-of-range scale values can induce overflow
* Malformed QTCs can cause silent corruption
* Precision mismatch may be exploitable as a side-channel

Runtime SHOULD validate all metadata before executing kernels.

---

# ============================================================

# **11. Informative Notes**

# ============================================================

* Mixed low-bit precision is safe when FP zones stabilize nonlinearities.
* Ternary domains significantly reduce compute load with predictable noise.
* Error envelopes create a tunable tradeoff between efficiency and accuracy.
* The SDS suite aligns quantization research with stable engineering practice.

---

# **End of SDS-ADD/1.0**
