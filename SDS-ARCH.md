Below is the clean-room RFC, formatted identically to the prior SDS specifications.

# ============================================================

# **SDS-ARCH — Transformer Quantization Architecture Map**

**Shadow Dynamic Systems — RFC SDS-ARCH/1.0**
**Status:** Draft
**Category:** Informational / Systems Architecture**
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Purpose
3. Scope
4. Terminology
5. High-Level Architecture Overview
6. Quantization Points in Transformer Pipelines
7. Dataflow Through a Quantized Transformer
8. Component-Level Requirements
9. Layer-Specific Quantization Rules
10. Error Propagation and Containment
11. Precision Separation Zones
12. Cross-Layer Dependencies
13. Model Export Architecture
14. Runtime Execution Path
15. Security Considerations
16. Informative Notes

---

# **1. Status of This Memo**

SDS-ARCH is an Informational/Systems Architecture RFC describing where quantization applies in a transformer, how quantized components interact, and how precision boundaries are maintained.
All content is mathematical or architectural.
No source code, models, kernels, or copyrighted material are referenced.

---

# **2. Purpose**

This document provides:

* A structural overview of quantization placement
* Precision boundaries across the transformer stack
* Dataflow between quantized and higher-precision components
* Constraints and invariants enforced across SDS-QNT, SDS-ATTN, SDS-KRN, SDS-QAT, SDS-CAL
* A unified architectural perspective for low-bit transformer deployment

This document **does not** define quantization math (see SDS-QNT), kernel mechanics (see SDS-KRN), or training (see SDS-QAT).

---

# **3. Scope**

SDS-ARCH covers:

* Encoder, decoder, and encoder–decoder transformer layouts
* Attention, FFN, projection, and normalization blocks
* KV-cache behavior
* Inference-time quantized dataflow
* Precision boundaries and conversion rules

It applies to:

* Pretrained frozen models
* Quantization-aware trained variants
* Ternary, 4-bit, and 8-bit mixed-precision systems

---

# **4. Terminology**

* **Q-tensor**: Quantized tensor
* **FP-tensor**: Higher-precision tensor (FP16, BF16, FP32)
* **LN**: Layer normalization
* **Attention block**: QKV projections, attention scores, softmax, and post-projection
* **FFN block**: Two linear layers with intermediate activation
* **KV-cache**: Autoregressive storage for K and V tensors

---

# **5. High-Level Architecture Overview**

Transformers under SDS quantization follow a **precision-zoned pipeline**:

```
FP Zone (Normalization & Residuals)
   ↓
Quantized Zone (Projections, Attention MatMul, FFN MatMul)
   ↓
FP Zone (Softmax, Nonlinearities, Residual Combine)
```

This zoning isolates nonlinearities and normalization in stable FP space while pushing linear transformations into low-bit space for efficiency.

---

# **6. Quantization Points in Transformer Pipelines**

### **6.1 Mandatory Quantization Points**

A compliant SDS low-bit architecture MUST quantize:

1. **Q, K, V projection weights**
2. **Q and K activations before attention score multiplication**
3. **FFN linear layers (first and second)**
4. **Output projection weights of attention**

### **6.2 Optional Quantization Points**

An implementation MAY quantize:

* Value activations
* Attention output activations
* FFN intermediate activations
* KV-cache (see SDS-CAL for rules)
* Embedding matrices
* LM head

### **6.3 Forbidden Quantization Points**

A compliant architecture MUST NOT quantize:

* LN affine parameters
* LN output values (unless using specialized Q-Norm variants)
* Softmax outputs
* Residual summation

These operations require numerical stability incompatible with low-bit representation.

---

# **7. Dataflow Through a Quantized Transformer**

The following illustrates the forward dataflow:

### **7.1 Layer Normalization (FP zone)**

[
\hat{X} = \operatorname{LN}(X) \quad\text{(FP)}
]

### **7.2 QKV Projections (Quantized zone)**

[
Q = \hat{X}W_Q,
K = \hat{X}W_K,
V = \hat{X}W_V
]

Where:

* (W_Q, W_K, W_V) are quantized
* Q, K MAY be quantized depending on SDS-QNT rules

### **7.3 Attention Scores (Quantized zone)**

[
S = QK^\top / \sqrt{d_k}
]

Score computations MAY occur in INT domain; scaling MUST obey SDS-ATTN.

### **7.4 Softmax (FP zone)**

[
A = \operatorname{softmax}(S) \quad\text{(FP only)}
]

Hybrid softmax approximations MUST NOT be quantized per SDS-ATTN.

### **7.5 Value Mixing (Quantized zone)**

[
O = A V
]

* (V) MAY be quantized
* Result MUST be promoted back to FP zone before residual addition

### **7.6 Output Projection (Quantized zone)**

[
Y = OW_O
]

Where (W_O) is quantized.

### **7.7 Final Residual Add (FP zone)**

[
X_{\text{next}} = X + Y
]

Residuals MUST remain FP for stability.

---

# **8. Component-Level Requirements**

### **8.1 Layer Normalization**

* MUST operate in FP
* MUST precede all quantized projections

### **8.2 Linear Projections**

* Weight quantization MUST obey SDS-QNT
* Activation scaling MUST originate from SDS-CAL

### **8.3 Attention MatMul**

* Q×K MUST obey precision rules defined in SDS-ATTN
* Scale factors MUST be attached to operands prior to MatMul

### **8.4 Softmax**

* MUST be FP
* MUST not be fused into a quantized representation

### **8.5 Nonlinearities (e.g., GELU)**

* MUST be FP
* MUST occur between the two FFN linear layers

### **8.6 FFN Linear Layers**

* MUST operate on quantized weights
* MAY operate on quantized activations
* MUST return FP values prior to residual addition

---

# **9. Layer-Specific Quantization Rules**

### **9.1 Multi-Head Attention**

Each head MAY have independent scale parameters.
Cross-head interference MUST NOT occur in scale computation.

### **9.2 Decoder-Only Models**

KV-cache quantization MUST follow SDS-CAL rules.

### **9.3 Encoder-Decoder Models**

Encoder attention and cross-attention MUST maintain distinct calibration profiles.

---

# **10. Error Propagation and Containment**

Quantization noise MUST be:

* Contained within linear projections
* Not amplified by FP nonlinearities
* Not allowed to propagate across layers without residual stabilization

Residual paths act as **error stabilizers**, ensuring:

[
X_{\text{next}} \approx X + \text{bounded noise}
]

Implementations MUST ensure boundedness per SDS-QNT and SDS-CAL.

---

# **11. Precision Separation Zones**

Quantized and FP zones MUST be separated by explicit conversion boundaries.

### **11.1 Allowed transitions**

**FP → INT:**

* Prior to QKV projections
* Prior to FFN linear layers

**INT → FP:**

* Prior to softmax
* Prior to nonlinearities
* Prior to residual combine

### **11.2 Requirements**

Conversions MUST be:

* Deterministic
* Saturation-aware
* Defined in metadata (see SDS-CAL)

---

# **12. Cross-Layer Dependencies**

Quantized layers MAY depend on:

* Calibration metadata
* Scaling families (SDS-QNT)
* Kernel semantics (SDS-KRN)

Implementations MUST ensure:

* Scale invariants preserved across layers
* No layer consumes incompatible scaling formats
* All per-layer decisions are explicitly encoded in exported metadata

---

# **13. Model Export Architecture**

An SDS-exported model MUST include:

* Quantized weight tensors
* Scale metadata (SDS-CAL)
* Quantizer configuration (SDS-QNT)
* Attention configuration (SDS-ATTN)
* Kernel capability matrix (SDS-KRN)

Nothing beyond the spec is required for inference reconstruction.

---

# **14. Runtime Execution Path**

The runtime MUST:

1. Load all scale metadata
2. Prepare all quantizers
3. Promote or demote tensors at precision boundaries
4. Dispatch kernels consistent with SDS-KRN
5. Maintain FP safety zones for nonlinearities
6. Ensure KV-cache retention matches SDS-CAL rules

---

# **15. Security Considerations**

Quantization metadata is security-sensitive:

* Invalid metadata may corrupt execution
* Incorrect scale values can induce overflow
* Precision conversion bugs may cause silent corruption

Implementations SHOULD verify metadata integrity before execution.

---

# **16. Informative Notes**

* Quantized linear layers form the computational backbone; FP zones maintain stability.
* SDS-ARCH harmonizes SDS-QNT, SDS-ATTN, SDS-KRN, SDS-QAT, SDS-CAL.
* Architecture maps ensure team separation: kernel teams, math teams, QAT teams, inference teams.
* This specification is suitable for model formats, runtime engines, and compiler backends.

---

# **End of SDS-ARCH/1.0**
