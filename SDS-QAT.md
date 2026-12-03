Below is the fourth clean-room document.

# ============================================================

# **SDS-QAT — Quantization-Aware Training Specification**

**Shadow Dynamic Systems — RFC SDS-QAT/1.0**
**Status:** Draft
**Category:** Standards Track
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Scope
3. Terminology
4. QAT High-Level Requirements
5. Forward Quantization Path
6. Gradient Approximation (STE)
7. Parametric Quantizers (Learnable s, β)
8. Blockwise Approximation Loss
9. End-to-End Quantization Path (E2E-QP)
10. Weight and Activation Synchronization Rules
11. Training Schedule Requirements
12. Stability Requirements
13. Correctness Criteria
14. Security Considerations
15. Informative Notes

---

# **1. Status of This Memo**

This document defines the **normative mathematical specification** for Quantization-Aware Training (QAT) within Shadow Dynamic Systems (SDS) transformer models.

It describes only **mathematical structures and training behavior**.
It contains **no implementation code**, **no kernel names**, and **no references to external repositories**.

Normative keywords conform to RFC 2119 / BCP 14.

---

# **2. Scope**

This RFC specifies:

* Forward-path quantization for training
* Straight-through estimator (STE) formulation
* Learnable quantization parameters
* Blockwise matching losses
* End-to-End Quantization Path (E2E-QP)
* Training schedule constraints
* Synchronization rules for activations and weights

It does **not** specify:

* Attention quantization rules (see SDS-ATTN)
* Kernel behavior (see SDS-KRN)
* Calibration (separate RFC forthcoming)

---

# **3. Terminology**

* **QAT**: Quantization-Aware Training
* **STE**: Straight-through estimator
* **Full-Precision Path**: Computation using real-valued tensors
* **Quantized Path**: Computation using quantized tensors
* **Block**: Contiguous subset of a tensor used for localized approximation loss
* **E2E-QP**: End-to-End Quantization Path, a fully quantized forward pass used intermittently in training

---

# **4. QAT High-Level Requirements**

A compliant SDS-QAT training system **MUST** support:

* A quantized forward path for activations and weights
* A full-precision path for gradient stability
* A gradient estimator to propagate gradients through quantization
* A blockwise loss aligning quantized and full-precision outputs
* A mechanism to schedule quantized vs. full-precision passes
* Parametric quantizers with learnable scale (s) and bias (β)

QAT MUST preserve functional equivalence to the quantized inference model.

---

# **5. Forward Quantization Path**

For any tensor (Z) (activation or weight):

### **5.1 Pre-Quantization Scaling**

If scaling is applied per SDS-QNT:

[
Z' = Z / s_Z
]

### **5.2 Quantization Operator**

Uniform integer quantization:

[
Z^{(q)} = \operatorname{clip}(\operatorname{round}(Z'/S), -Q_{\max}, Q_{\max})
]

### **5.3 Reconstruction**

[
\hat{Z} = Z^{(q)} \cdot S
]

The forward pass **MUST** use (\hat{Z}) in all quantized operations.

### **5.4 Dual-Path Requirement**

* The **forward pass during quantized steps MUST use (\hat{Z})**.
* The **full-precision forward path MUST use Z**.

---

# **6. Gradient Approximation (STE)**

During backpropagation through the rounding operator, a straight-through estimator MUST be used.

Let:

[
Z^{(q)} = \operatorname{round}(Z')
]

Define gradient approximation:

[
\frac{\partial Z^{(q)}}{\partial Z'} \approx 1 \quad \text{for } |Z'| \le Q_{\max}
]

and

[
\frac{\partial Z^{(q)}}{\partial Z'} \approx 0 \quad \text{outside representable range}
]

Requirements:

1. STE MUST pass gradients unchanged within representable region.
2. STE MUST zero gradients outside representable region.
3. STE MUST NOT introduce learnable parameters.
4. Gradient clipping MAY be applied but MUST maintain the above relationship.

---

# **7. Parametric Quantizers (Learnable s, β)**

A parametric quantizer introduces:

* Learnable scale (s) (step size)
* Learnable bias (β) (offset)

### **7.1 Forward Quantization**

[
Q_\theta(Z) = \operatorname{clip}\Bigl(\operatorname{round}((Z - \beta)/s), Q_{\min}, Q_{\max}\Bigr)
]

### **7.2 Reconstruction**

[
\hat{Z} = s \cdot Q_\theta(Z) + \beta
]

### Requirements:

1. Scale (s) MUST be constrained to positive values.
2. Offset (β) SHOULD be initialized to 0 unless empirical calibration suggests otherwise.
3. Gradients MUST propagate to (s) and β.
4. Training MUST maintain numerical stability of (s).
5. Scale and bias MUST remain shared within the granularity defined in SDS-QNT (tensor, channel, token, or group).

---

# **8. Blockwise Approximation Loss**

Blockwise loss encourages quantized outputs to match full-precision outputs locally.

### **8.1 Block Definition**

Let (B) be any contiguous block of elements in:

* A hidden-state tensor
* Layer output
* KV-cache segment
* Attention score vector

### **8.2 Block Loss**

[
\mathcal{L}*{\text{block}} =
\sum*{B} |Y_B - \hat{Y}_B|_2^2
]

Where:

* (Y_B) = full-precision output
* (\hat{Y}_B) = quantized-path output

### **8.3 Requirements**

1. Blockwise loss MUST be computed at least once per training step.
2. Blocks MAY be of fixed or variable size.
3. Block indexing MUST be deterministic or sampled randomly with fixed seed.
4. (\lambda) (weight on block loss) MUST be configurable.

---

# **9. End-to-End Quantization Path (E2E-QP)**

E2E-QP defines a full forward pass using only quantized tensors.

### Requirements:

1. E2E-QP MUST be executed at a regular interval (e.g., every N training steps).
2. E2E-QP MUST compute outputs using only reconstructed quantized tensors.
3. E2E-QP MUST share quantization metadata (scales, offsets) with inference mode.
4. E2E-QP outputs MUST be used to compute blockwise losses.
5. E2E-QP MUST NOT replace the primary (full-precision) gradient path.

### Informative:

Regular E2E quantization stabilizes training for extremely low bit-widths.

---

# **10. Weight and Activation Synchronization Rules**

### **10.1 Matched Scaling**

For any layer:

[
Z'*{\text{weights}} \text{ and } Z'*{\text{activations}}
]

MUST use:

* **SQ-Split** or
* **SQ-Unified**

as defined in SDS-QNT, consistently for the entire layer.

### **10.2 Metadata Synchronization**

Scales used in QAT MUST be identical to those used in inference.

### **10.3 No Mixed-Granularity**

Granularity (tensor/channel/group/token) MUST match during:

* Forward path
* E2E-QP
* Inference export

### **10.4 Prohibited Behaviors**

* Dynamically reassigning scales after inference export
* Using STE-modified values to update scale metadata

---

# **11. Training Schedule Requirements**

A compliant SDS-QAT schedule MUST satisfy:

### **11.1 Dual-Path Training**

Every training step MUST compute:

* One full-precision forward/backward pass
* One quantized-path forward evaluation (can be partial)

### **11.2 E2E-QP Frequency**

E2E-QP MUST occur at least:

[
\text{every } N_{\text{E2E}} \le 256 \text{ training steps}
]

### **11.3 Warm-Up Period**

Quantization MAY be disabled during the first (W) steps,
but MUST be enabled no later than 5% into total training.

### **11.4 Learning Rate Dynamics**

Training MUST allow:

* Independent learning rate for (s) and β
* Potentially lower LR for quantizer parameters

### **11.5 Stabilization Phases**

Implementations SHOULD provide:

* A phase with fixed (s)
* A phase with learnable (s)

---

# **12. Stability Requirements**

### **12.1 No Divergence**

Training MUST NOT diverge due to:

* scale collapse: (s \to 0)
* scale explosion: (s \to \infty)
* offset explosion: (β \to \infty)

Implementations MUST guarantee:

[
s_{\min} \le s \le s_{\max}
]

for finite (s_{\min} > 0), (s_{\max} < \infty).

### **12.2 Gradual Quantizer Update**

Updates to (s) and β MUST:

* NOT exceed configured rate
* NOT introduce discontinuities in inference state

### **12.3 Numerical Precision**

All quantizer parameters MUST be stored in FP16 or higher.

---

# **13. Correctness Criteria**

An SDS-QAT implementation MUST be considered correct if:

### **13.1 Quantized-Path Alignment**

[
|Y - \hat{Y}|*2^2 \le \epsilon*{\text{block}}
]

### **13.2 E2E-QP Equivalence**

E2E-QP forward outputs MUST match inference-time outputs up to quantization noise tolerance.

### **13.3 Stability of Scale Parameters**

Quantization parameters MUST converge to a stable distribution.

### **13.4 Performance Threshold**

Inference perplexity degradation MUST remain:

[
\Delta \text{PPL} < 0.1 \quad \text{(recommended)}
]

---

# **14. Security Considerations**

QAT introduces few security risks.
Implementations SHOULD:

* Verify stability of scale metadata
* Prevent unbounded gradients through quantizer parameters
* Ensure reproducibility of quantized path

---

# **15. Informative Notes**

* QAT is essential below 3 bits for weights and below 8 bits for activations.
* Blockwise loss allows scalable approximation of large models.
* E2E-QP frequency influences convergence speed.
* Learnable offsets (β) allow recovery of asymmetric distributions.
* Separate learning rates for scale and model parameters often stabilizes training.

---

# **End of SDS-QAT/1.0**

---
