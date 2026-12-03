Below is the next clean-room RFC.

# ============================================================

# **SDS-CAL — Calibration & Validation Specification**

**Shadow Dynamic Systems — RFC SDS-CAL/1.0**
**Status:** Draft
**Category:** Standards Track
**Author:** Clean-Room Specification Unit
**Last Updated:** 2025-11-15

# ============================================================

## **Table of Contents**

1. Status of This Memo
2. Scope
3. Terminology
4. Calibration Overview
5. Calibration Dataset Requirements
6. Activation Statistics Collection
7. Weight Statistics Collection
8. Scaling Parameter Computation
9. Calibration Modes
10. Metadata Storage Requirements
11. Export and Reproducibility Rules
12. Validation Protocol
13. Correctness Criteria
14. Security Considerations
15. Informative Notes

---

# **1. Status of This Memo**

This document defines the **normative specification** for calibration and validation of quantized transformer models in Shadow Dynamic Systems (SDS).
It contains **no code**, **no references**, and all definitions are strictly mathematical and behavioral.

Normative terms conform to RFC 2119 / BCP 14.

---

# **2. Scope**

SDS-CAL defines:

* Requirements for calibration datasets
* How activation statistics MUST be extracted
* How weight statistics MUST be interpreted
* How scaling parameters MUST be computed
* How calibration metadata MUST be stored and exported
* Validation tests and correctness criteria

It does **not** define:

* QAT (see SDS-QAT)
* Scaling mathematics (see SDS-QNT)
* Attention rules (see SDS-ATTN)
* Kernel semantics (see SDS-KRN)

---

# **3. Terminology**

* **Calibration**: The process of estimating activation and weight ranges for quantization.
* **Statistic**: Any derived value such as max, percentile, or moving average.
* **Calibration Set (D)**: Dataset used for collecting activation ranges.
* **Scale Metadata**: Values required to reconstruct quantizers at inference time.
* **Layer Block**: A transformer sub-layer or computation unit.

---

# **4. Calibration Overview**

An SDS-compliant implementation **MUST** complete calibration prior to exporting a quantized model for inference.

Calibration MUST:

* Use representative inputs,
* Compute activation ranges per chosen granularity,
* Compute scale parameters for use in quantization,
* Validate numerical stability,
* Produce reproducible metadata.

Calibration MAY be:

* Static (offline)
* Dynamic (online runtime adaptation), provided invariants are preserved

---

# **5. Calibration Dataset Requirements**

Let (D) be the calibration dataset.

### **5.1 Size**

An SDS-compliant calibration MUST use:

[
N_{\text{cal}} \in [64, 1024]
]

### **5.2 Data Distribution**

Dataset (D) MUST:

* Contain actual user-like or model-like inputs
* Avoid degenerate or constant inputs
* Represent the domain the model will operate in

### **5.3 Determinism**

Dataset (D) MUST be:

* Fixed and reproducible
* Indexed deterministically

---

# **6. Activation Statistics Collection**

Let activations be (X \in \mathbb{R}^{B\times T\times d}).

Per-channel activation maxima MUST be computed:

[
A_{j} = \operatorname{percentile}(|X_{:, :, j}|, p)
]

Where:

* (p \in \{99, 99.9, 100\}) MUST be user-selectable
* For percentile < 100, interpolation MUST be well-defined
* For tokenwise scaling, statistics MUST be computed over token slices

### **6.1 Granularities**

Implementations MUST support:

* Per-tensor
* Per-channel
* Per-group
* Per-token

The chosen granularity MUST match SDS-QNT during inference.

### **6.2 Multi-Pass Requirement**

Activation statistics MUST aggregate values across **all** samples in calibration dataset (D).

---

# **7. Weight Statistics Collection**

Weight tensors MUST be scanned for absolute maxima:

[
B_j = \max |W_{:,j}|
]

### Requirements:

1. Weights MUST be evaluated in full precision.
2. No percentile behavior is permitted for weights.
3. If groupwise quantization is used, B_j MUST be per-group.

---

# **8. Scaling Parameter Computation**

Scaling MUST follow the definitions from SDS-QNT:

### **8.1 SQ-Split**

[
s_j = \frac{A_j^\alpha}{B_j^{1-\alpha}}
]

### **8.2 SQ-Unified**

[
s_j = \left(\frac{A_j}{B_j}\right)^\alpha
]

### Requirements:

1. Both scaling families MUST be supported.
2. α MUST be in the closed interval ([0, 1]).
3. α SHOULD be consistent across each layer unless explicitly configured.
4. Scale values MUST remain finite and positive:
   [
   s_{\min} \le s_j \le s_{\max}
   ]

---

# **9. Calibration Modes**

SDS-CAL defines three valid modes.

---

## **9.1 Static Calibration (Normative)**

All statistics are collected offline.
Scales are computed once and stored.

### Requirements:

* MUST be reproducible
* MUST operate on fixed dataset
* MUST store all scale metadata

---

## **9.2 Dynamic Calibration (Optional)**

Statistics MAY be updated online:

[
A_j^{(t)} = \max\big(A_j^{(t-1)},; \operatorname{percentile}(|X^{(t)}|, p)\big)
]

### Requirements:

* MUST NOT break determinism of exported quantized model
* MUST freeze scales before inference export

---

## **9.3 Hybrid Calibration (Optional)**

A combination of static and dynamic modes.

* Static phase collects coarse statistics
* Dynamic phase refines on real data
* Export final scales deterministically

---

# **10. Metadata Storage Requirements**

Calibration MUST produce a metadata object containing:

### **10.1 Required Fields**

For every quantized layer and channel/group:

* (A_j) (activation maxima or percentiles)
* (B_j) (weight maxima)
* Scaling family (SQ-Split or SQ-Unified)
* α value used
* Bit-width(s) used
* Granularity
* Group size (if applicable)
* Token-dependent flags (if applicable)

### **10.2 Invariance Requirement**

Exported metadata MUST remain:

* Unchanged during inference
* Identical across runs
* Sufficient to reproduce scale values exactly

### **10.3 Serialization Format**

Metadata MUST be serializable into:

* A deterministic structured record
* With canonical ordering

---

# **11. Export and Reproducibility Rules**

### **11.1 Reproducible Export**

Given:

* Calibration set (D)
* Model weights
* α
* Chosen scaling family
* Granularity configuration

The exported metadata MUST be bit-for-bit reproducible.

### **11.2 Deterministic Scale Computation**

Scale computation MUST NOT depend on:

* Non-deterministic hardware behavior
* Random seeds
* Thread schedules

---

# **12. Validation Protocol**

A compliant implementation MUST perform validation on the calibrated quantization scheme.

### **12.1 Range Validation**

For every channel j:

[
\frac{A_j}{s_j} \le Q_{\max}
]

and

[
B_j s_j \le Q_{\max}
]

### **12.2 Reconstruction Test**

Using test-set (D_{\text{val}}) (distinct from calibration set):

[
|XW - \hat{X}'\hat{W}'|*2^2 \le \epsilon*{\text{val}}
]

Tolerance MUST be user-configurable.

### **12.3 Distributional Convergence**

Activated distributions before/after quantization MUST match shape up to quantization noise:

[
\operatorname{shape}(X) \approx \operatorname{shape}(\hat{X}')
]

### **12.4 Attention Sensitivity Test**

Attention scores must preserve ordering:

[
(QK^\top)_a > (QK^\top)_b \Rightarrow (\hat{Q}\hat{K}^\top)_a \ge (\hat{Q}\hat{K}^\top)*b - \delta*{\text{attn}}
]

---

# **13. Correctness Criteria**

Calibration is correct if:

### **13.1 Dynamic Range Integrity**

All channels obey representability constraints for chosen bit-width.

### **13.2 Scale Stability**

Scales are numerically stable:

[
s_{\min} \le s_j \le s_{\max}
]

### **13.3 Inference-Path Equivalence**

Quantized inference with calibrated scales MUST reproduce E2E-QP behavior from SDS-QAT within tolerance.

### **13.4 Perplexity Bound (Informative)**

[
\Delta\text{PPL} < 0.1
]

### **13.5 No Runtime Overflow**

All reconstructed values MUST remain representable in chosen accumulator precision.

---

# **14. Security Considerations**

Calibration introduces metadata that MUST remain trusted.
Implementations SHOULD:

* Validate metadata integrity on load
* Avoid corruption of scale parameters
* Reject malformed calibration records
* Prevent negative or infinite scale values

---

# **15. Informative Notes**

* Percentile-based activation statistics reduce sensitivity to outliers.
* Groupwise calibration allows local adaptation.
* Tokenwise calibration is especially robust for attention.
* α provides a continuum between weight-dominant and activation-dominant scaling.
* Validation is essential for ternary or sub-3-bit quantization.
* Calibration may be distributed across devices but MUST remain deterministic.

---

# **End of SDS-CAL/1.0**

---
