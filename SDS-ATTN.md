Below is the next clean-room RFC.

# ============================================================

# **SDS-ATTN — Attention Quantization Specification**

**Shadow Dynamic Systems — RFC SDS-ATTN/1.0**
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
5. Attention Input Quantization (Q, K, V)
6. Score Quantization and Reconstruction
7. Scaling Behavior for Attention Path
8. Outlier Management (Optional)
9. Per-Head and Per-Token Quantization
10. Softmax Precision Requirements
11. KV-Cache Quantization Requirements
12. Correctness Criteria
13. Security Considerations
14. Informative Notes

---

# **1. Status of This Memo**

This document defines the **normative mathematical specification** for quantization of attention computations within the Shadow Dynamic Systems (SDS) low-bit transformer architecture.

Normative keywords (**MUST**, **SHOULD**, **MAY**) follow RFC 2119 / BCP 14.

This is a clean-room specification and includes **no code**, **no references to external implementations**, and **no copyrighted identifiers**.

---

# **2. Scope**

SDS-ATTN specifies:

* Quantization of **queries (Q)**
* Quantization of **keys (K)**
* Quantization of **values (V)**
* Scaling rules for attention pathways
* Score reconstruction
* Constraints on softmax precision
* KV-cache quantization
* Outlier management options
* Normative behavior for per-head/per-token granularity

This document does **not** cover:

* Weight quantization (see SDS-QNT)
* Kernel or packed-bit computation details (see SDS-KRN)
* Training procedures (covered elsewhere)

---

# **3. Terminology**

* **Activation**: A vector or matrix representing a transformer-layer intermediate.
* **Head**: A single attention head.
* **Token**: A position in the sequence.
* **Quantizer**: A mapping from ℝ to integers in a bounded range.
* **Scale**: A positive scalar controlling dynamic range prior to quantization.
* **Q, K, V**: Query, Key, and Value tensors.
* **Score Matrix**: (S = QK^\top).

---

# **4. Requirements Overview**

An SDS-compliant attention module **MUST** support:

* Quantization of Q and K to **shared bit-width k_QK**
* Quantization of V to **possibly different bit-width k_V**
* Per-head and per-token quantization
* Softmax evaluation in **higher precision**
* Reconstruction of attention scores using quantized values
* Quantization of the KV-cache

The design ensures correctness under extremely low precision.

---

# **5. Attention Input Quantization**

Let:

* (Q \in \mathbb{R}^{B \times T \times d_h})
* (K \in \mathbb{R}^{B \times T \times d_h})
* (V \in \mathbb{R}^{B \times T \times d_h})

Define bit-widths:

* **k_QK** for Q and K (typically 4 or 8)
* **k_V** for V (typically 8)

---

## **5.1 Scaling**

For any tensor (Z \in \{Q, K, V\}):

Let:
[
Z^{(q)} = \operatorname{clip}(\operatorname{round}(Z / s_Z), -Q_{\max}, Q_{\max})
]

Where (s_Z) MUST be:

* Per-head scale, OR
* Per-token, OR
* Per-tensor

Consistent with calibration rules defined in SDS-QNT.

Implementations **MUST NOT** mix granularity for the same tensor.

---

## **5.2 Reconstruction**

[
\hat{Z} = Z^{(q)} \cdot s_Z
]

The reconstructed (\hat{Z}) MUST satisfy numeric stability constraints (Section 12).

---

# **6. Score Quantization and Reconstruction**

Attention scores use reconstructed quantized Q and K.

Normative requirement:

[
S = QK^\top \approx (Q^{(q)}K^{(q)\top})(s_Q s_K)
]

Where:

* (Q^{(q)}, K^{(q)}) are integer-valued
* (s_Q s_K) is a floating-point scaling term

The multiplication **MUST** be performed in at least **integer accumulation width ≥ 32 bits**.

---

# **7. Scaling Behavior for Attention Path**

The attention path MUST respect:

* Either **SQ-Split** scaling
* Or **SQ-Unified** scaling

As defined in SDS-QNT, applied **per channel** before quantization.

### Constraints:

1. Scaling MUST be consistent for Q and K within a head.
2. Scaling for V MAY differ, but MUST be defined per-head or per-channel.
3. Scaling MUST be computed using calibrated maxima or percentiles.
4. Scaling MUST maintain numeric range suitable for k-bit quantization.

---

# **8. Outlier Management (Optional)**

Implementations MAY choose to perform outlier mitigation.

### **8.1 Centering**

One optional method is:

[
\tilde{Q} = Q - \mu_Q
]

Where:

[
\mu_Q = \operatorname{mean}(Q \text{ along feature dim})
]

### **8.2 Threshold Masking**

Define threshold (T).
Partition:

[
Q = Q_{\text{normal}} + Q_{\text{outlier}}
]

Where:

[
Q_{\text{outlier}} = Q \cdot \mathbf{1}_{|Q| > T}
]

**Q_outlier MUST NOT be quantized.**
It passes through in higher precision.

Outlier propagation MUST maintain the original functional form of attention.

---

# **9. Per-Head and Per-Token Quantization**

An SDS implementation **MUST** support at least:

### **9.1 Per-Head Quantization**

Each attention head independently computes:

[
s_{Z,h} = \frac{\max |Z_h|}{Q_{\max}}
]

Where (Z \in \{Q,K,V\}).

### **9.2 Per-Token Quantization**

For Q and K, implementations MUST support tokenwise scaling:

[
s_{Z,(b,t)} = \frac{\max |Z_{b,t,:}|}{Q_{\max}}
]

Where:

* (b) = batch index
* (t) = token index

Token-level scaling improves dynamic range for long sequence inference and MUST preserve monotonicity in score computation.

---

# **10. Softmax Precision Requirements**

The softmax operation MUST be computed in:

* FP16 or higher
* Using reconstructed (dequantized) scores
* With numeric stabilization (subtracting max along the attention axis)

Integer-domain softmax is NOT permitted.

Softmax MUST apply to:

[
\hat{S} = (Q^{(q)}K^{(q)\top})(s_Q s_K)
]

NOT to raw integer scores.

---

# **11. KV-Cache Quantization Requirements**

Retrieval of cached keys/values MUST respect:

[
K^{(q)}*{\text{cache}} = \operatorname{round}(K*{\text{past}}/s_K),;
V^{(q)}*{\text{cache}} = \operatorname{round}(V*{\text{past}}/s_V)
]

and reconstruction:

[
\hat{K}*{\text{cache}} = s_K K^{(q)}*{\text{cache}},\quad
\hat{V}*{\text{cache}} = s_V V^{(q)}*{\text{cache}}
]

The following MUST hold:

* The same scale used during the original quantization MUST be reused for cached entries.
* Implementations MUST retain scale metadata per head or per channel for each layer.
* Implementations MUST NOT mix quantization granularities across time steps.

---

# **12. Correctness Criteria**

### **12.1 Score Reconstruction Accuracy**

For all heads:

[
| QK^\top - \hat{Q}\hat{K}^\top |*2^2 \le \epsilon*{\text{scores}}
]

### **12.2 Softmax Stability**

Softmax MUST NOT produce:

* Overflow
* Underflow
* NaN
* Inf

### **12.3 Monotonicity Preservation**

For any fixed Q:

If (K_a \cdot Q > K_b \cdot Q) in full precision, the quantized system MUST preserve ordering:

[
\hat{K}_a \cdot \hat{Q} \ge \hat{K}_b \cdot \hat{Q}
]

except within tolerance (\delta) defined by quantization noise models.

### **12.4 Head Independence**

Each head MUST remain independently quantized and must not introduce cross-head scaling interactions.

---

# **13. Security Considerations**

No additional security surfaces beyond normal numerical computation.
Implementations SHOULD validate scale metadata integrity to prevent malformed KV-cache entries.

---

# **14. Informative Notes**

* Lower bit-width for Q/K is generally more impactful than for V.
* Per-token quantization improves dynamic range for long-context inference.
* Outlier management is optional but improves quantization stability.
* SQ-Split + tokenwise scaling yields robust quantization across heterogeneous batches.
* Maintaining consistent scaling across cached keys/values is essential for autoregressive correctness.

---

# **End of SDS-ATTN/1.0**

---
