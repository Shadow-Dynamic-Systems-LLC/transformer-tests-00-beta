# Ternary Attention Experiment

Test whether ternary quantization can preserve attention **routing/ordering** rather than exact reconstruction.

## Key Insight

Attention is fundamentally about **routing information** to the right positions. If the top-k attended positions are preserved after ternarization, the model might still work even if exact score values differ significantly.

This is different from the weight quantization approach (which failed with 30-50% reconstruction error). Here we're asking: **does ternarizing Q/K or the score matrix preserve the attention pattern?**

## Quick Start

```bash
cd experiments/07_ternary_attention

# Basic demo with random data
python ternary_attention_probe.py

# Parameter sweep to find best configuration
python ternary_attention_probe.py --sweep

# Test on real GPT-2 activations
python ternary_attention_probe.py --gpt2

# Test with model hooks (minimal surgery)
python test_with_hooks.py --model gpt2 --text "Hello world"
```

## Ternary Modes

| Mode | What's Ternarized | Formula |
|------|-------------------|---------|
| `qk` | Q and K vectors | `q_t, k_t ∈ {-1,0,+1}`, then `scores = q_t·k_t^T / √d` |
| `scores` | Score matrix directly | `S_t ∈ {-1,0,+1} × scale` after computing `S = QK^T/√d` |

## Target Metrics (What "Good" Looks Like)

| Metric | Target | Meaning |
|--------|--------|---------|
| `topk_overlap_attn` | ≥ 0.7 (k=32) | Routing mostly preserved |
| `spearman_scores` | ≥ 0.6 | Ranking broadly preserved |
| `js_attn` | ≤ 0.1-0.2 | Attention distributions similar |
| `out_cosine` | ≥ 0.9 | Output vectors aligned |

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tau` | 0.5 | Threshold multiplier: `threshold = tau × scale` |
| `scale` | per_vector | `per_vector` or `per_head` |
| `topk` | 32 | Number of positions for overlap metrics |
| `use_topk_attn` | False | Use top-k masking instead of full softmax |

### Parameter Tuning

- **tau too high** → scores go dead (too many zeros)
- **tau too low** → near sign-only, no sparsity, ordering may degrade
- **softmax over ternary** → many ties → try `use_topk_attn=True`

## Using with Real Models (Minimal Surgery)

### Strategy

1. Hook into a transformer block to intercept Q, K, V
2. Replace ONLY the attention score computation with ternary path
3. Keep everything else unchanged:
   - Original projection weights (untouched)
   - Original V path (full precision)
   - Original MLP (untouched)

### Example: Hooking GPT-2

```python
from transformers import GPT2Model
from ternary_attention_probe import ternarize_vectors, TernaryConfig

model = GPT2Model.from_pretrained("gpt2")

def ternary_attention_hook(module, args, kwargs, output):
    """Replace attention computation with ternary version."""
    # Extract Q, K from the attention layer
    hidden_states = args[0]

    # Get Q, K, V from c_attn projection
    qkv = module.c_attn(hidden_states)
    q, k, v = qkv.split(module.split_size, dim=2)

    # Reshape to [B, H, T, D]
    q = q.view(B, T, H, D).transpose(1, 2)
    k = k.view(B, T, H, D).transpose(1, 2)

    # TERNARY: quantize Q and K
    cfg = TernaryConfig(mode="qk", tau=0.5, scale="per_vector")
    q_t, q_s = ternarize_vectors(q, tau=cfg.tau, scale_mode=cfg.scale)
    k_t, k_s = ternarize_vectors(k, tau=cfg.tau, scale_mode=cfg.scale)

    # Reconstruct and compute scores
    q_hat = q_t * q_s
    k_hat = k_t * k_s
    scores = torch.matmul(q_hat, k_hat.transpose(-2, -1)) / math.sqrt(D)

    # Continue with standard attention (V unchanged)
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)

    return out

# Register hook
model.h[0].attn.register_forward_hook(ternary_attention_hook)
```

See `test_with_hooks.py` for a complete implementation.

## Experimental Results

### GPT-2 All Layers (Long Sequence, ~100 tokens)

**mode=qk, tau=0.5, topk=8:**
```
Layer |  overlap | spearman |   js_div | logit_cos | match
------------------------------------------------------------
    0 |   0.5731 |   0.8303 |   0.1080 |    0.9196 |     ✓
    1 |   0.4645 |   0.7718 |   0.1120 |    0.9977 |     ✓
    2 |   0.5691 |   0.8690 |   0.1872 |    0.9964 |     ✓
   ...
   11 |   0.5027 |   0.7370 |   0.1947 |    0.9910 |     ✓

Summary:
  Avg topk_overlap: 0.5160   (~52% of top-8 positions preserved)
  Avg spearman:     0.7861   (good rank correlation)
  Avg js_div:       0.2046
  Layers matching:  10/12    (83% produce same next token)
```

**mode=scores, tau=0.5, topk=8:**
```
Summary:
  Avg topk_overlap: 0.3642   (lower overlap)
  Avg spearman:     0.7397
  Avg js_div:       0.1423   (better JS divergence)
  Layers matching:  11/12    (92% produce same next token)
```

### Key Finding: Single-Token Metrics Are Misleading

Single-token metrics looked promising:
- ~50% top-8 overlap (half of top attended positions preserved)
- ~0.78 spearman correlation (ranking mostly preserved)
- 10-11/12 layers produce same next token
- Logit cosine similarity >0.93

**But autoregressive generation completely breaks:**

```
Baseline:  "The capital of France is the capital of the French Republic..."
Ternary:   "The capital of France is of of of of of of of of of of..."

Baseline:  "In the year 2024, the United States will have..."
Ternary:   "In the year 2024, the the the the the the the the the..."
```

Even selective ternary (skipping sensitive layers) produces the same collapse.

**Why**: Errors compound during generation. Each token's small error shifts the distribution slightly, and over many steps this causes attention to collapse into repetitive patterns.

**Conclusion**: Ternary attention requires Quantization-Aware Training (QAT), not post-training application

---

## Failure Mode Analysis

Ran `failure_analysis.py` to test hypotheses from the literature:

### Hypothesis A: Softmax + quantized scores is unstable
**Result**: Top-k gating (k=8,16,32) doesn't help. Same collapse pattern.

### Hypothesis C: Teacher Forcing Reveals the Real Problem
**Result**: CRITICAL FINDING

```
Under teacher forcing:
  Mean logit cosine:  0.9991  ← Looks great!
  Top-1 match rate:   5.00%   ← Actually terrible!
  Max KL divergence:  12.6    ← Explodes!
```

**Key insight**: High cosine similarity does NOT mean correct predictions. The logit vectors can be highly correlated but have completely different argmax.

This explains everything:
- Our cosine metrics (0.93-0.99) looked promising
- But the actual token predictions were wrong
- Even 1 wrong token per step → exponential divergence in generation

### Hypothesis D: Pre/post mask quantization
**Result**: Doesn't matter. Both collapse identically.

### Root Cause
Ternary quantization shifts probability mass **away from the correct next token** even when overall logit geometry is preserved. The model confidently predicts the wrong token at every step.

## Where This Will Fail

1. **Very long sequences** - more positions → harder to preserve top-k
2. **High tau values** - too aggressive thresholding kills the signal
3. **Low tau values** - becomes sign-only quantization, loses sparsity benefits
4. **Softmax over many ties** - ternary scores have many tied values
   - Mitigation: use `use_topk_attn=True` for hard top-k routing

## Files

| File | Description |
|------|-------------|
| `ternary_attention_probe.py` | Core experiment with AttentionProbe class |
| `test_with_hooks.py` | Hook-based testing on real models |
| `README.md` | This file |

## Next Steps

If ordering metrics look good:
1. Test end-to-end generation quality with ternary attention
2. Measure perplexity impact
3. Consider which layers are most/least sensitive
4. Explore mixed precision: ternary attention + FP16 MLP
