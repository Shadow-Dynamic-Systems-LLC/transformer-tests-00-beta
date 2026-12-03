Below is the first document in the series.

# ============================================================

# **SDS-QNT — Quantization & Scaling Specification**

**Shadow Dynamic Systems — RFC SDS-QNT/1.0**
**Status:** Draft
**Category:** Standards Track
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Scope
3. Terminology
4. Quantization Granularity Requirements
5. Quantization Operators
6. Scaling Laws (SQ-Split and SQ-Unified)
7. Activation Quantization
8. Weight Quantization
9. Group-wise Quantization
10. KV-Cache Quantization
11. Calibration Protocol
12. Correctness Criteria
13. Security Considerations
14. Informative Notes

---

# **1. Status of This Memo**

This document defines the **normative mathematical specification** for quantization and scaling procedures used within Shadow Dynamic Systems (SDS) low-bit transformer architectures.

This RFC uses the terminology defined in **RFC 2119 / BCP 14** for normative requirement levels:
**MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT**, and **MAY**.

This document contains **no implementation details**, **no code**, and **no repository references**.
It defines only mathematical objects and behavioral requirements.

---

# **2. Scope**

This RFC specifies:

* Tensor quantization operators
* Scaling functions for activation–weight balancing
* Weight quantization (ternary and uniform)
* Activation quantization
* Group-wise and per-channel quantization
* KV-cache quantization
* Calibration procedures
* Correctness criteria

This RFC does **not** specify:

* Attention quantization (see **SDS-ATTN**)
* Kernel structures or low-bit GEMM operations (see **SDS-KRN**)
* Training procedures (separate RFC)

---

# **3. Terminology**

* **Tensor**: A finite multidimensional array in ℝⁿ.
* **Channel**: A logical index along which activation or weight scaling is performed.
* **Group**: A contiguous set of tensor elements quantized with shared scale.
* **k-bit Quantization**: Mapping real values to integers in ([-Q_{\max}, Q_{\max}]) with (Q_{\max} = 2^{k-1} - 1).
* **Scale (s)**: A positive real value dividing or multiplying a tensor prior to quantization.
* **SQ-Split**: Scaling law with complementary exponents on activation and weight maxima.
* **SQ-Unified**: Scaling law applying a unified exponent to the activation/weight ratio.
* **Calibration Set (D)**: A finite dataset used to estimate activation ranges.

---

# **4. Quantization Granularity Requirements**

An SDS-compliant implementation **MUST** support:

1. **Per-tensor quantization**
2. **Per-channel quantization**
3. **Per-group quantization**
4. **Per-token quantization** (for activations)

An implementation **MAY** restrict granularity at deployment time but **MUST** preserve mathematical behavior defined herein.

---

# **5. Quantization Operators**

## **5.1 Uniform k-bit Quantizer (Normative)**

For any tensor (Z):

Define:
[
Q_{\max} = 2^{k-1}-1
]

Define scale:
[
S(Z) = \frac{\max |Z|}{Q_{\max}}
]

Define quantized tensor:
[
Z^{(q)} = \operatorname{clip}\left(\operatorname{round}(Z/S(Z)), -Q_{\max}, Q_{\max}\right)
]

Define reconstructed tensor:
[
\hat{Z} = Z^{(q)} \cdot S(Z)
]

Any implementation MUST produce (\hat{Z}) consistent with these definitions.

---

# **6. Scaling Laws (Normative)**

Let:

* (X_{:,j}) = activation channel
* (W_{:,j}) = weight channel

Define:

[
A_j = \max |X_{:,j}|,\qquad B_j = \max |W_{:,j}|
]

Implementations **MUST** support both scaling families:

---

## **6.1 SQ-Split Scaling**

[
s^{\text{split}}_j(\alpha) = \frac{A_j^\alpha}{B_j^{1-\alpha}}
]

Scaled tensors:
[
X'*{:,j} = X*{:,j} / s_j,\quad W'*{:,j} = W*{:,j} s_j
]

Properties (informative):

* Asymmetric
* Depends on absolute magnitudes (A_j, B_j)

---

## **6.2 SQ-Unified Scaling**

[
s^{\text{unified}}_j(\alpha) = \left(\frac{A_j}{B_j}\right)^\alpha
]

Scaled tensors:
[
X'*{:,j} = X*{:,j} / s_j,\quad W'*{:,j} = W*{:,j} s_j
]

Properties (informative):

* Symmetric
* Lives in ratio/log-space

---

## **6.3 Scaling Requirements**

Implementations **MUST**:

* Apply the same scale factor to activations and weights for matching channels.
* Respect invariance of the effective function (XW).
* Support (\alpha \in [0,1]).

Implementations **SHOULD** allow α to be configurable at layer or channel granularity.

---

# **7. Activation Quantization**

Activation quantization **MUST** follow:

[
X^{(q)} = Q_k(X')
]

where (Q_k) is the uniform k-bit quantizer defined in Section 5.

Implementations **SHOULD** support:

* Per-channel activation quantization
* Per-token activation quantization

---

# **8. Weight Quantization**

Implementations **MUST** support:

---

## **8.1 Ternary Quantization (Ternary-A)**

Define:
[
\Delta = \frac{1}{N}\sum |W|
]

Define ternary mapping:
[
W^{(q)}_{i} = \Delta \cdot \operatorname{clip}(\operatorname{round}(W_i/\Delta), -1, 1)
]

---

## **8.2 Thresholded Ternary Quantization (Ternary-B)**

Define threshold:
[
\Delta_t = c \cdot \mathbb{E}[|W|]
]

Define quantization:
[
W^{(q)} =
\begin{cases}
+\Delta^+ & W > \Delta_t \\
0 & |W| \le \Delta_t \\
-\Delta^- & W < -\Delta_t
\end{cases}
]

---

## **8.3 Uniform Weight Quantization**

As defined in Section 5.

---

# **9. Group-wise Quantization**

Implementation **MUST** support group-wise uniform quantization.

Given group (G) of size (g):

[
S(G) = \frac{\max_{i\in G} |Z_i|}{Q_{\max}}
]

Quantized group:
[
Z^{(q)}*G = \operatorname{clip}\left(\operatorname{round}(Z_G / S(G)), -Q*{\max}, Q_{\max}\right)
]

Groups MAY be defined along any tensor dimension.

---

# **10. KV-Cache Quantization (Normative)**

During autoregressive inference, cached keys/values MUST be quantized using:

[
K_{\text{cache}}^{(q)} = \operatorname{round}(K_{\text{past}} / s_K)
]
[
V_{\text{cache}}^{(q)} = \operatorname{round}(V_{\text{past}} / s_V)
]

and reconstructed with:

[
\hat{K}*{\text{cache}} = s_K \cdot K*{\text{cache}}^{(q)},\qquad
\hat{V}*{\text{cache}} = s_V \cdot V*{\text{cache}}^{(q)}
]

Quantization granularity (per-tensor, per-head, per-channel) MUST be consistent with attention rules in SDS-ATTN.

---

# **11. Calibration Protocol**

Implementations **MUST** support a calibration procedure:

### **11.1 Calibration Dataset**

A finite dataset (D) of size (N_{\text{cal}}), where (N_{\text{cal}} \in [64, 1024]).

### **11.2 Activation Statistics**

For each channel (j):

[
A_j = \operatorname{percentile}(|X_{:,j}|, p)
]

with (p \in \{99, 99.9, 100\}).

Weights use their full maxima:

[
B_j = \max |W_{:,j}|
]

### **11.3 Scaling Computation**

A valid SDS implementation MUST compute:

* Either **SQ-Split**
* Or **SQ-Unified**
* Or a combination permitted by the user

### **11.4 Calibration Requirements**

* MUST be deterministic given dataset and α
* MUST use same numerical precision as inference

---

# **12. Correctness Criteria**

An implementation MUST be considered correct if:

### **12.1 Functional Correctness**

The reconstructed outputs satisfy:

[
|XW - \hat{X}'\hat{W}'|_2^2 \le \epsilon
]

for a configured tolerance (\epsilon).

### **12.2 Perplexity Bound (Informative but Recommended)**

For LLMs:

[
\Delta \text{PPL} < 0.1
]

### **12.3 Stability**

Implementation MUST NOT produce:

* Overflow or underflow in the target precision
* NaN or Inf values during inference

### **12.4 Bit-Exactness**

For fixed quantizer configuration:

* Quantized values MUST be identical across runs
* Scale computation MUST be identical across runs

---

# **13. Security Considerations**

Quantization operations introduce no new security surfaces beyond normal numerical processing.
Implementers SHOULD verify correctness of scale handling to avoid unbounded growth or collapse of values.

---

# **14. Informative Notes**

* SQ-Split and SQ-Unified differ in sensitivity to absolute vs relative magnitudes.
* Group-wise quantization improves approximation but increases metadata size.
* Calibration percentile (p) affects robustness against outliers.
* Ternary formulations offer extreme compression but reduce representational capacity.

---

# **End of SDS-QNT/1.0**

---
