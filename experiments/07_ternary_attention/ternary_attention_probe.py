#!/usr/bin/env python3
"""
Ternary-attention experiment in PyTorch (drop-in, live, no MLP changes)

Goal:
  - Ternarize Q/K OR ternarize attention score matrix S = QK^T / sqrt(d)
  - Evaluate ordering stability (top-k overlap / rank corr), NOT reconstruction error

Key Insight:
  Attention is about ROUTING information to the right positions. If the top-k
  attended positions are preserved after ternarization, the model might still
  work even if exact score values differ significantly.

Works with:
  - Custom attention blocks
  - torch.nn.MultiheadAttention (with a small wrapper) if you can access Q/K

Usage:
    python ternary_attention_probe.py
    python ternary_attention_probe.py --sweep   # Run parameter sweep
    python ternary_attention_probe.py --gpt2    # Test on real GPT-2
"""

import math
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Quantization utilities
# ----------------------------

@dataclass
class TernaryConfig:
    mode: str = "qk"             # "qk" or "scores"
    tau: float = 0.5             # threshold multiplier relative to per-vector scale
    scale: str = "per_vector"    # "per_vector" or "per_head"
    topk: int = 32               # for ordering metrics
    use_topk_attn: bool = False  # if True, compare routing via top-k mask rather than softmax


def _per_vector_scale(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    x: [B, H, T, D] -> scale [B, H, T, 1]
    Using mean absolute value. (LSQ-ish for sign quant if q is sign and no zeros.)
    """
    return x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def _per_head_scale(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    x: [B, H, T, D] -> scale [B, H, 1, 1]
    """
    return x.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(eps)


def ternarize_vectors(x: torch.Tensor, tau: float, scale_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ternarize vectors with a 0 bucket: q in {-1,0,+1} and return (q, scale).
    Reconstruction is: x_hat = q * scale, where scale is per-vector or per-head.

    Threshold = tau * scale
    """
    if scale_mode == "per_vector":
        s = _per_vector_scale(x)
    elif scale_mode == "per_head":
        s = _per_head_scale(x)
    else:
        raise ValueError(f"scale_mode must be per_vector or per_head, got {scale_mode}")

    thr = tau * s
    q = torch.zeros_like(x)
    q = torch.where(x >= thr, torch.ones_like(x), q)
    q = torch.where(x <= -thr, -torch.ones_like(x), q)
    # x_hat = q * s
    return q, s


def ternarize_scores(scores: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    scores: [B, H, T, T]
    Ternarize scores directly. We use per-row scale (per query position):
      scale = mean(|scores|) over keys -> [B,H,T,1]
    Threshold = tau * scale
    """
    eps = 1e-8
    s = scores.abs().mean(dim=-1, keepdim=True).clamp_min(eps)  # [B,H,T,1]
    thr = tau * s
    q = torch.zeros_like(scores)
    q = torch.where(scores >= thr, torch.ones_like(scores), q)
    q = torch.where(scores <= -thr, -torch.ones_like(scores), q)
    return q, s


# ----------------------------
# Ordering metrics
# ----------------------------

@torch.no_grad()
def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """
    a, b: [B,H,T,T] scores or attention weights
    returns overlap ratio in [0,1] per [B,H,T]
    """
    k = min(k, a.size(-1))
    ia = torch.topk(a, k=k, dim=-1).indices
    ib = torch.topk(b, k=k, dim=-1).indices
    # set-intersection size via broadcasting
    # ia: [...,k], ib: [...,k]
    eq = (ia.unsqueeze(-1) == ib.unsqueeze(-2))  # [...,k,k]
    inter = eq.any(dim=-1).sum(dim=-1).float()   # [...,k] -> count matches
    return inter / float(k)


@torch.no_grad()
def spearman_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Spearman rank correlation per row.
    a, b: [B,H,T,T]
    returns corr: [B,H,T]
    """
    # rank data by argsort(argsort(.))
    ra = torch.argsort(torch.argsort(a, dim=-1), dim=-1).float()
    rb = torch.argsort(torch.argsort(b, dim=-1), dim=-1).float()
    ra = ra - ra.mean(dim=-1, keepdim=True)
    rb = rb - rb.mean(dim=-1, keepdim=True)
    num = (ra * rb).sum(dim=-1)
    den = torch.sqrt((ra ** 2).sum(dim=-1) * (rb ** 2).sum(dim=-1)).clamp_min(1e-8)
    return num / den


@torch.no_grad()
def jensen_shannon(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    JS divergence per row for attention distributions.
    p, q: [B,H,T,T] and must be probabilities (sum=1 along last dim)
    returns: [B,H,T]
    """
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=-1)
    kl_qm = (q * (q / m).log()).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


# ----------------------------
# Baseline attention + ternary variants
# ----------------------------

class AttentionProbe(nn.Module):
    """
    Minimal attention block that exposes baseline scores/attn and ternary variants.
    Does NOT touch MLP. Use this to wrap a model layer or to prototype standalone.

    Input x: [B,T,C]
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = dropout

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,C] -> [B,H,T,D]
        B, T, C = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return x

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B,H,T,D] -> [B,T,C]
        B, H, T, D = x.shape
        x = x.transpose(1, 2).contiguous().view(B, T, H * D)
        return x

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,   # broadcastable to [B,H,T,T] with -inf for masked
        cfg: Optional[TernaryConfig] = None
    ) -> Dict[str, torch.Tensor]:
        cfg = cfg or TernaryConfig()

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        # baseline scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]
        if attn_mask is not None:
            scores = scores + attn_mask

        # baseline attn
        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # output (baseline)
        out = torch.matmul(attn, v)  # [B,H,T,D]
        out = self.out_proj(self._merge_heads(out))

        # ternary variants
        if cfg.mode == "qk":
            q_q, q_s = ternarize_vectors(q, tau=cfg.tau, scale_mode=cfg.scale)
            k_q, k_s = ternarize_vectors(k, tau=cfg.tau, scale_mode=cfg.scale)
            # reconstruct for dot-product: q_hat = q_q*q_s, k_hat = k_q*k_s
            q_hat = q_q * q_s
            k_hat = k_q * k_s
            scores_t = torch.matmul(q_hat, k_hat.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores_t = scores_t + attn_mask

        elif cfg.mode == "scores":
            q_raw = scores
            q_sc, q_s = ternarize_scores(q_raw, tau=cfg.tau)
            scores_t = q_sc * q_s

        else:
            raise ValueError("cfg.mode must be 'qk' or 'scores'")

        # ternary attn
        if cfg.use_topk_attn:
            k_eff = min(cfg.topk, scores_t.size(-1))
            idx = torch.topk(scores_t, k=k_eff, dim=-1).indices
            mask = torch.full_like(scores_t, float("-inf"))
            mask.scatter_(-1, idx, 0.0)
            attn_t = F.softmax(scores_t + mask, dim=-1)
        else:
            attn_t = F.softmax(scores_t, dim=-1)
        attn_t = F.dropout(attn_t, p=self.dropout, training=self.training)

        out_t = torch.matmul(attn_t, v)
        out_t = self.out_proj(self._merge_heads(out_t))

        return {
            "out_baseline": out,
            "out_ternary": out_t,
            "scores_baseline": scores,
            "scores_ternary": scores_t,
            "attn_baseline": attn,
            "attn_ternary": attn_t,
        }


@torch.no_grad()
def evaluate_ordering(outputs: Dict[str, torch.Tensor], topk: int) -> Dict[str, float]:
    s0 = outputs["scores_baseline"]
    s1 = outputs["scores_ternary"]
    a0 = outputs["attn_baseline"]
    a1 = outputs["attn_ternary"]

    ov = topk_overlap(s0, s1, k=topk).mean().item()
    sp = spearman_corr(s0, s1).mean().item()
    js = jensen_shannon(a0, a1).mean().item()

    # also: topk overlap on attention weights directly (often more relevant)
    ov_attn = topk_overlap(a0, a1, k=topk).mean().item()

    # output drift (not the goal, but useful sanity)
    out0 = outputs["out_baseline"]
    out1 = outputs["out_ternary"]
    out_cos = F.cosine_similarity(out0.flatten(1), out1.flatten(1), dim=-1).mean().item()
    out_rel = (out0 - out1).norm() / (out0.norm() + 1e-8)
    out_rel = out_rel.item()

    return {
        "topk_overlap_scores": ov,
        "topk_overlap_attn": ov_attn,
        "spearman_scores": sp,
        "js_attn": js,
        "out_cosine": out_cos,
        "out_rel_l2": out_rel,
    }


# ----------------------------
# Quick demo (standalone)
# ----------------------------

def demo(device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    torch.manual_seed(0)

    B, T, C = 2, 128, 512
    H = 8
    x = torch.randn(B, T, C, device=device)

    attn = AttentionProbe(embed_dim=C, num_heads=H, dropout=0.0).to(device).eval()

    # Compare two variants:
    variants = [
        TernaryConfig(mode="qk", tau=0.5, scale="per_vector", topk=32),
        TernaryConfig(mode="scores", tau=0.5, scale="per_vector", topk=32),
    ]

    for cfg in variants:
        outputs = attn(x, cfg=cfg)
        metrics = evaluate_ordering(outputs, topk=cfg.topk)
        print(f"\n=== cfg: mode={cfg.mode}, tau={cfg.tau}, scale={cfg.scale}, topk={cfg.topk} ===")
        for k, v in metrics.items():
            print(f"{k:>22s}: {v: .4f}")


# ----------------------------
# Parameter sweep
# ----------------------------

def parameter_sweep(device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    """Sweep over tau and scale modes to find best configuration."""
    torch.manual_seed(42)

    B, T, C = 4, 256, 768  # GPT-2 small dimensions
    H = 12
    x = torch.randn(B, T, C, device=device)

    attn = AttentionProbe(embed_dim=C, num_heads=H, dropout=0.0).to(device).eval()

    print("=" * 80)
    print("PARAMETER SWEEP: Ternary Attention Ordering Stability")
    print("=" * 80)
    print(f"Config: B={B}, T={T}, C={C}, H={H}")
    print()

    results = []

    for mode in ["qk", "scores"]:
        for tau in [0.3, 0.5, 0.7, 1.0]:
            for scale in ["per_vector", "per_head"]:
                for topk in [8, 16, 32, 64]:
                    cfg = TernaryConfig(mode=mode, tau=tau, scale=scale, topk=topk)
                    outputs = attn(x, cfg=cfg)
                    metrics = evaluate_ordering(outputs, topk=topk)

                    results.append({
                        "mode": mode,
                        "tau": tau,
                        "scale": scale,
                        "topk": topk,
                        **metrics
                    })

    # Sort by topk overlap
    results.sort(key=lambda r: r["topk_overlap_attn"], reverse=True)

    print("\nTop 10 configurations by attention top-k overlap:")
    print("-" * 100)
    print(f"{'mode':>8} {'tau':>5} {'scale':>12} {'topk':>5} | "
          f"{'overlap_attn':>12} {'overlap_score':>13} {'spearman':>10} {'js_attn':>10} {'out_cos':>10}")
    print("-" * 100)

    for r in results[:10]:
        print(f"{r['mode']:>8} {r['tau']:>5.1f} {r['scale']:>12} {r['topk']:>5} | "
              f"{r['topk_overlap_attn']:>12.4f} {r['topk_overlap_scores']:>13.4f} "
              f"{r['spearman_scores']:>10.4f} {r['js_attn']:>10.4f} {r['out_cosine']:>10.4f}")

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print("""
Key metrics:
  - topk_overlap_attn: % of top-k attended positions preserved (higher = better)
  - spearman_scores: Rank correlation of attention scores (higher = better)
  - js_attn: Jensen-Shannon divergence of attention distributions (lower = better)
  - out_cosine: Cosine similarity of output vectors (higher = better)

For ternary attention to work:
  - topk_overlap_attn > 0.8: Good routing preservation
  - spearman > 0.9: Good ordering preservation
  - out_cosine > 0.95: Low output drift
""")

    return results


# ----------------------------
# Test on real GPT-2
# ----------------------------

def test_gpt2_attention(device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    """Test ternary attention on real GPT-2 activations."""
    try:
        from transformers import GPT2Model, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required. Install with: pip install transformers")
        return

    print("=" * 80)
    print("TESTING TERNARY ATTENTION ON REAL GPT-2")
    print("=" * 80)

    # Load GPT-2
    print("Loading GPT-2...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2").to(device).eval()

    # Sample texts
    texts = [
        "The capital of France is Paris, which is known for",
        "In machine learning, attention mechanisms allow models to",
        "The quick brown fox jumps over the lazy dog and then",
    ]

    for text in texts:
        print(f"\nInput: {text[:50]}...")

        # Tokenize
        inputs = tokenizer(text, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]

        # Get embeddings through GPT-2
        with torch.no_grad():
            # Get hidden states from first layer
            outputs = model(input_ids, output_hidden_states=True)
            hidden = outputs.hidden_states[1]  # After first layer

        # Create probe with GPT-2 dimensions
        probe = AttentionProbe(embed_dim=768, num_heads=12, dropout=0.0).to(device).eval()

        # Copy weights from GPT-2 layer 0
        with torch.no_grad():
            # GPT-2 uses combined QKV projection, we need to split
            c_attn = model.h[0].attn.c_attn.weight.data  # [768, 2304]
            q_w, k_w, v_w = c_attn.split(768, dim=1)
            probe.q_proj.weight.copy_(q_w.T)
            probe.k_proj.weight.copy_(k_w.T)
            probe.v_proj.weight.copy_(v_w.T)
            probe.out_proj.weight.copy_(model.h[0].attn.c_proj.weight.data.T)

        # Test configurations
        configs = [
            TernaryConfig(mode="qk", tau=0.5, scale="per_vector", topk=16),
            TernaryConfig(mode="qk", tau=0.7, scale="per_vector", topk=16),
            TernaryConfig(mode="scores", tau=0.5, scale="per_vector", topk=16),
        ]

        # Use hidden states from GPT-2 as input
        x = outputs.hidden_states[0]  # Embeddings

        for cfg in configs:
            out = probe(x, cfg=cfg)
            metrics = evaluate_ordering(out, topk=cfg.topk)

            print(f"  {cfg.mode:>6} tau={cfg.tau:.1f} {cfg.scale:>10}: "
                  f"overlap={metrics['topk_overlap_attn']:.3f} "
                  f"spearman={metrics['spearman_scores']:.3f} "
                  f"js={metrics['js_attn']:.4f} "
                  f"cos={metrics['out_cosine']:.3f}")


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="Ternary Attention Probe")
    parser.add_argument("--sweep", action="store_true", help="Run parameter sweep")
    parser.add_argument("--gpt2", action="store_true", help="Test on real GPT-2")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.sweep:
        parameter_sweep(device)
    elif args.gpt2:
        test_gpt2_attention(device)
    else:
        demo(device)


if __name__ == "__main__":
    main()
