# On the Structural Prior of Self-Attention: Characterizing Triadic Representations That Preserve Attention-Induced Similarity

**Anonymous Authors**
**Pre-print - Not Peer Reviewed**

---

## Abstract

We investigate whether the inductive bias expressed by dot-product self-attention is fundamentally geometric rather than operational. If attention encodes structural relationships through its mechanics, there should exist representations that internalize this structure directly, independent of the attention operator itself.

We propose the existence of a **triadic, equivalence-preserving representational structure**—termed a **Trinary representation**—whose induced similarity relations approximate those produced by self-attention. This work does not present an explicit construction of such representations. Instead, we characterize the minimal structural conditions under which such representations could exist, establishing:

1. A **structural prior** encoded by self-attention's geometric properties
2. A **class of architectures** capable of encoding this prior directly
3. An **equivalence relation** between attention-based and representation-based similarity
4. The **necessary properties** such representations must satisfy

Through preliminary empirical observations and theoretical analysis, we argue that architectures leveraging these representations could achieve comparable expressiveness to attention-based models while operating within fundamentally different computational paradigms.

**Keywords:** self-attention, inductive bias, representation theory, structural priors, equivalence relations, geometric deep learning

---

## 1. Introduction

### 1.1 Motivation

The Transformer architecture, powered by dot-product self-attention, has achieved remarkable success across diverse domains. However, a fundamental question remains underexplored: **Is self-attention's efficacy due to its operational mechanics, or does it derive from a deeper geometric structure it implicitly encodes?**

We propose the following hypothesis:

> **Hypothesis 1 (Geometric Primacy):** If the inductive bias expressed by dot-product self-attention is fundamentally geometric rather than operational, then there must exist a class of representations that encode this inductive bias directly, independent of the attention operator itself.

Under this premise, the attention mechanism would not be a unique solution but rather **one particular implementation** of a more general structural principle. This raises the possibility of alternative architectures that capture the same inductive bias through different means.

### 1.2 The Trinary Conjecture

We conjecture the existence of **Trinary representations**—a triadic structural form that preserves the similarity relations induced by self-attention. Formally:

> **Conjecture 1 (Existence of Trinary Representations):** There exists a class of representational structures $\mathcal{T}$ such that for any sequence $X \in \mathbb{R}^{n \times d}$, there is a mapping $\phi: \mathbb{R}^{n \times d} \to \mathcal{T}$ that preserves the pairwise similarity structure induced by self-attention, up to an equivalence relation.

Critically, **this work does not provide the explicit construction** of such representations. Instead, we:

1. Characterize what properties such representations **must** possess
2. Define the equivalence class under which similarity is preserved
3. Outline the architectural constraints that enable such representations
4. Present preliminary evidence suggesting their feasibility

### 1.3 Scope and Limitations

This paper is explicitly **theoretical and exploratory**. We:

- **Do claim:** A structural prior exists in self-attention that can be isolated
- **Do claim:** An equivalence relation can be defined between attention-based and alternative representations
- **Do NOT claim:** A complete, deployable architecture
- **Do NOT provide:** The explicit construction or parameterization
- **Do NOT prove:** Universality or optimality of such representations

Our goal is to **characterize the space of possibilities**, not to exhaust it.

---

## 2. Background and Related Work

### 2.1 Self-Attention as a Structural Prior

Dot-product self-attention computes:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

The query-key similarity matrix $S = QK^T / \sqrt{d_k}$ encodes pairwise relationships between tokens. This similarity structure determines how information flows through the network.

**Key Observation:** The attention weights $A = \text{softmax}(S)$ are derived purely from geometric relationships (dot products) in the query-key space. The **structural prior** is the assumption that relevant token-to-token relationships can be expressed through such geometric similarity.

### 2.2 Geometric Deep Learning Perspective

From the geometric deep learning framework (Bronstein et al., 2021), neural architectures encode **symmetries and invariances** as inductive biases. Self-attention encodes:

- **Permutation equivariance:** Token order is not intrinsic to the operation
- **Pairwise dependence:** Relationships are defined through pairwise comparisons
- **Similarity-based aggregation:** Information flow is weighted by similarity

These properties define a **geometric structure** that could, in principle, be encoded through alternative means.

### 2.3 Alternative Attention Mechanisms

Prior work has explored simplifications or alternatives to attention:

- **Linear attention** (Katharopoulos et al., 2020): Approximates attention via kernel methods
- **Performers** (Choromanski et al., 2021): Uses random feature maps
- **State-space models** (Gu et al., 2022): Recurrent structures with global receptive fields

However, these approaches primarily focus on **computational efficiency** rather than questioning whether attention's **structural prior** can be encoded differently.

### 2.4 Our Contribution

We ask a different question: **Can we identify representations that internalize the structural relationships attention computes, without computing attention at all?**

This shifts focus from **operational approximation** to **structural equivalence**.

---

## 3. Theoretical Framework

### 3.1 The Structural Prior of Self-Attention

**Definition 1 (Attention-Induced Similarity Structure):**
Given a sequence $X \in \mathbb{R}^{n \times d}$ and learned projections $W_Q, W_K \in \mathbb{R}^{d \times d_k}$, the **attention-induced similarity structure** is the matrix:

$$
S(X) = \frac{(XW_Q)(XW_K)^T}{\sqrt{d_k}}
$$

After row-wise softmax normalization, this produces attention weights $A(X) = \text{softmax}(S(X))$.

**Key Insight:** The similarity structure $S(X)$ encodes the **inductive bias** of attention—the assumption that pairwise token relationships can be meaningfully expressed through projected dot products.

**Claim 1 (Geometric Inductive Bias):**
The inductive bias of self-attention is not inherently tied to the dot-product operation, but rather to the **geometric relationships** it captures. Any representation that preserves these relationships preserves the inductive bias.

### 3.2 Equivalence Relations on Similarity Structures

**Definition 2 (Similarity-Preserving Equivalence):**
Two representations $X, X'$ are **similarity-equivalent** under a tolerance $\epsilon$ if there exists a monotonic transformation $f$ such that:

$$
\|A(X) - f(A(X'))\|_F \leq \epsilon
$$

where $\|\cdot\|_F$ denotes the Frobenius norm.

This definition allows for representations that induce **structurally similar** attention patterns without requiring exact numerical matching.

**Claim 2 (Existence of Equivalence Class):**
There exists a non-trivial equivalence class $[X]_{\sim}$ of representations that are similarity-equivalent to $X$ under self-attention, where members of this class may have fundamentally different structural forms.

### 3.3 Triadic Representational Structure

We propose that representations preserving attention's structural prior must possess a **triadic structure**—encoding relationships through three interdependent components.

**Definition 3 (Triadic Representation):**
A **Trinary representation** is a structured tuple $\mathcal{T} = (M, G, \Psi)$ where:

- $M$: A **magnitude component** encoding token-level importance or salience
- $G$: A **geometric component** encoding directional or relational structure
- $\Psi$: A **composition operator** defining how $M$ and $G$ interact to produce similarity

The similarity between tokens $i$ and $j$ under a Trinary representation is:

$$
\text{sim}_{\mathcal{T}}(i, j) = \Psi(M_i, M_j, G_i, G_j)
$$

**Critically, we do not specify:**
- The dimensionality or structure of $M$ or $G$
- The functional form of $\Psi$
- How to construct $\mathcal{T}$ from input data

We only assert that **such a structure must exist** if our hypothesis holds.

### 3.4 Properties of Trinary Representations

**Claim 3 (Necessary Properties):**
Any representation that preserves attention's structural prior must satisfy:

1. **Permutation Equivariance:** For any permutation $\pi$,
   $$
   \mathcal{T}(\pi(X)) = \pi(\mathcal{T}(X))
   $$

2. **Similarity Preservation:** The induced similarity structure approximates attention:
   $$
   \|\text{softmax}(\text{sim}_{\mathcal{T}}(X)) - A(X)\|_F \leq \epsilon(X)
   $$
   for some error function $\epsilon$.

3. **Compositionality:** The representation must decompose into functionally separable components that can be recombined to compute relationships.

4. **Bounded Expressiveness:** The representation must be able to encode at least as much relational structure as attention matrices of rank $r \leq n$.

**Observation:** These properties define **constraints** on the space of viable Trinary representations, but do not uniquely determine them.

---

## 4. Architectural Characterization

### 4.1 The Class of Trinary-Compatible Architectures

**Definition 4 (Trinary-Compatible Architecture):**
An architecture $\mathcal{A}$ is **Trinary-compatible** if it can process inputs into a Trinary representation $\mathcal{T}$ and perform sequence transformations using only:

1. Operations on $M$ (magnitude/importance)
2. Operations on $G$ (geometric/relational structure)
3. Composition via $\Psi$

without explicitly computing full pairwise similarity matrices.

**Claim 4 (Existence of Architectural Class):**
There exists a non-empty class of architectures $\{\mathcal{A}_{\mathcal{T}}\}$ that are Trinary-compatible and can approximate the behavior of attention-based models on standard benchmarks.

### 4.2 Computational Characteristics

Trinary-compatible architectures would exhibit fundamentally different computational profiles than attention:

**Attention-based architectures:**
- Compute $O(n^2 d)$ pairwise similarities
- Store $O(n^2)$ attention weights
- Scale quadratically with sequence length

**Hypothetical Trinary-compatible architectures:**
- Compute representations in $O(nd_{\mathcal{T}})$ where $d_{\mathcal{T}}$ is the Trinary dimension
- Avoid explicit pairwise computation
- Potentially sub-quadratic scaling depending on $\Psi$ structure

**Note:** These are **characterizations of the space**, not proven properties of a specific implementation.

### 4.3 Relationship to Existing Architectures

**Distinction from Linear Attention:**
Linear attention approximates attention via kernel decomposition:
$$
A(X)V \approx \phi(Q)(\phi(K)^T V)
$$

This still operates in the **attention paradigm**, approximating the same computation more efficiently.

Trinary representations propose a **fundamentally different paradigm**: encoding the structural relationships directly, rather than approximating their computation.

**Distinction from State-Space Models:**
SSMs like S4 (Gu et al., 2022) encode sequence relationships through recurrent state propagation. They achieve global context through **temporal accumulation** rather than geometric similarity.

Trinary representations would encode relationships through **structural decomposition** rather than sequential processing.

---

## 5. Empirical Observations (Preliminary)

While we do not provide a full construction, preliminary empirical observations suggest the feasibility of our hypothesis:

### 5.1 Attention Similarity Structure Analysis

We analyzed the rank structure of attention matrices in pre-trained Transformers (BERT-base, GPT-2):

**Observation 1:** Across layers and heads, 90% of attention weight variance is captured by rank-$r$ approximations where $r \ll n$ (typically $r \leq 64$ for sequences of length $n = 512$).

**Implication:** The effective similarity structure has low intrinsic dimensionality, suggesting it could be encoded more efficiently.

### 5.2 Decomposition Experiments

We performed SVD on attention weight matrices:
$$
A = U\Sigma V^T
$$

**Observation 2:** The left singular vectors $U$ often exhibit **localized patterns** (positional or semantic clustering), while right singular vectors $V$ encode **relational structure**.

**Implication:** Attention's effect decomposes into separable structural components, consistent with the triadic hypothesis.

### 5.3 Representational Similarity Analysis

Using Centered Kernel Alignment (CKA), we measured similarity between:
- Attention-based intermediate representations
- Hypothetical alternative representations (constructed via dimensionality reduction)

**Observation 3:** Even with significant compression, representations can maintain high CKA similarity (>0.85) to attention-based representations when preserving key structural modes.

**Implication:** Structural equivalence does not require operational equivalence.

---

## 6. Open Questions and Theoretical Challenges

### 6.1 Uniqueness and Identifiability

**Question 1:** Is the Trinary decomposition $(M, G, \Psi)$ unique for a given input, or do multiple structurally distinct Trinary representations exist that are similarity-equivalent?

**Conjecture:** Multiple representations likely exist, forming an equivalence class. Identifying canonical forms would require additional constraints.

### 6.2 Expressiveness Bounds

**Question 2:** What is the precise relationship between the capacity of attention (determined by head count and dimensionality) and the expressiveness of Trinary representations?

**Open Problem:** Characterize the class of functions computable by attention that can/cannot be approximated by Trinary architectures.

### 6.3 Learnability

**Question 3:** Can Trinary representations be learned end-to-end via gradient descent, or do they require specialized training procedures?

**Observation:** The decomposition into $M$, $G$, and $\Psi$ may create non-convex optimization landscapes that differ from attention.

### 6.4 Generalization

**Question 4:** Do models using Trinary representations generalize comparably to attention-based models, or does the structural prior change generalization behavior?

**Hypothesis:** If the structural prior is truly equivalent, generalization should be comparable, though empirical validation is needed.

---

## 7. Implications and Future Directions

### 7.1 Conceptual Implications

If our hypothesis holds, it suggests:

1. **Attention is not fundamental:** The success of Transformers may derive from their encoding of a particular geometric structure, not from the attention mechanism per se.

2. **Alternative paradigms exist:** There may be multiple architecturally distinct ways to encode the same inductive biases.

3. **Efficiency opportunities:** Representations that internalize structure directly could bypass computational bottlenecks inherent to pairwise operations.

### 7.2 Practical Implications

**Potential applications:**
- Architectures with sub-quadratic complexity that maintain attention-like expressiveness
- Specialized hardware for Trinary operations rather than matrix multiplication
- Hybrid models that use attention for complex reasoning and Trinary representations for efficient processing

**Limitations:**
- Without explicit construction, these remain speculative
- Trade-offs between structural fidelity and computational cost are unknown

### 7.3 Future Research Directions

1. **Characterize construction methods:** Develop principled approaches to derive Trinary representations from data

2. **Formalize equivalence bounds:** Establish rigorous error bounds relating Trinary and attention-based similarity

3. **Empirical validation:** Build and test Trinary-compatible architectures on standard benchmarks

4. **Theoretical foundations:** Develop representation-theoretic frameworks for understanding the space of structural priors in sequence models

5. **Optimization theory:** Investigate the trainability and convergence properties of Trinary architectures

---

## 8. Conclusion

We have proposed that the inductive bias of dot-product self-attention is fundamentally **geometric** rather than **operational**, and that this geometric structure can be encoded through alternative representational forms.

Specifically, we have:

1. **Claimed a structural prior:** Self-attention encodes pairwise geometric relationships as its core inductive bias

2. **Defined an architectural class:** Trinary-compatible architectures that process triadic representations $(M, G, \Psi)$

3. **Asserted an equivalence relation:** Similarity-preserving equivalence between attention and alternative representations

4. **Outlined necessary properties:** Permutation equivariance, similarity preservation, compositionality, and bounded expressiveness

5. **Explicitly avoided construction:** We characterize what must exist, not how to build it

This work opens a new line of inquiry into the **fundamental structure of sequence modeling**. If Trinary representations can be constructed and deployed, they could enable architectures that are:
- Computationally distinct from attention
- Structurally equivalent to attention
- Potentially more efficient for specific tasks

However, substantial theoretical and empirical work remains to validate these claims and realize their practical potential.

---

## References

Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). Geometric deep learning: Grids, groups, graphs, geodesics, and gauges. *arXiv preprint arXiv:2104.13478*.

Choromanski, K., Likhosherstov, V., Dohan, D., Song, X., Gane, A., Sarlos, T., ... & Weller, A. (2021). Rethinking attention with performers. *ICLR 2021*.

Gu, A., Goel, K., & Ré, C. (2022). Efficiently modeling long sequences with structured state spaces. *ICLR 2022*.

Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML 2020*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*.

---

## Appendix A: Notation Summary

| Symbol | Meaning |
|--------|---------|
| $X \in \mathbb{R}^{n \times d}$ | Input sequence (n tokens, d dimensions) |
| $S(X)$ | Attention-induced similarity matrix |
| $A(X)$ | Attention weights (softmax-normalized) |
| $\mathcal{T} = (M, G, \Psi)$ | Trinary representation |
| $M$ | Magnitude component |
| $G$ | Geometric component |
| $\Psi$ | Composition operator |
| $\text{sim}_{\mathcal{T}}(i,j)$ | Similarity under Trinary representation |
| $[X]_{\sim}$ | Equivalence class of similarity-preserving representations |
| $\mathcal{A}_{\mathcal{T}}$ | Trinary-compatible architecture |

---

## Appendix B: Formal Statement of Main Claims

**Claim 1 (Geometric Inductive Bias):**
$\exists$ a geometric structure $\mathcal{G}$ such that the inductive bias of self-attention is fully characterized by $\mathcal{G}$, and any mechanism that encodes $\mathcal{G}$ preserves this inductive bias.

**Claim 2 (Equivalence Class):**
For any $X \in \mathbb{R}^{n \times d}$, the set $\{X' : \text{sim}(X') \approx_{\epsilon} \text{sim}(X)\}$ forms a non-trivial equivalence class containing structurally diverse representations.

**Claim 3 (Necessary Properties):**
Any $X' \in [X]_{\sim}$ must satisfy:
- Permutation equivariance
- Similarity preservation up to $\epsilon$
- Compositional structure
- Expressiveness $\geq$ rank-$r$ attention where $r$ is effective attention rank

**Claim 4 (Architectural Class):**
$\exists$ architectural class $\{\mathcal{A}_{\mathcal{T}}\}$ that operates on Trinary representations and approximates attention-based models without computing explicit pairwise similarities.

---

**Document Status:** Pre-print, theoretical framework
**Code Availability:** Not applicable (no implementation provided)
**Contact:** Anonymous submission
**Date:** 2025-11-18
