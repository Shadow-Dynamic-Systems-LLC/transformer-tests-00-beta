#!/usr/bin/env python3
"""
Test ternary attention on real models using hooks (minimal surgery).

Strategy:
  1. Hook into transformer attention layers
  2. Replace ONLY the Q·K^T score computation with ternary version
  3. Keep everything else unchanged:
     - Original projection weights
     - Original V path (full precision)
     - Original MLP

Usage:
    python test_with_hooks.py --model gpt2
    python test_with_hooks.py --model gpt2 --layer 0 --tau 0.5
    python test_with_hooks.py --model gpt2 --text "The capital of France is"
    python test_with_hooks.py --model gpt2 --all-layers  # Test all layers
"""

import argparse
import math
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TernaryConfig:
    mode: str = "qk"
    tau: float = 0.5
    scale: str = "per_vector"
    topk: int = 32
    use_topk_attn: bool = False


def _per_vector_scale(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def _per_head_scale(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(eps)


def ternarize_vectors(x: torch.Tensor, tau: float, scale_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if scale_mode == "per_vector":
        s = _per_vector_scale(x)
    else:
        s = _per_head_scale(x)

    thr = tau * s
    q = torch.zeros_like(x)
    q = torch.where(x >= thr, torch.ones_like(x), q)
    q = torch.where(x <= -thr, -torch.ones_like(x), q)
    return q, s


def ternarize_scores(scores: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    eps = 1e-8
    s = scores.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
    thr = tau * s
    q = torch.zeros_like(scores)
    q = torch.where(scores >= thr, torch.ones_like(scores), q)
    q = torch.where(scores <= -thr, -torch.ones_like(scores), q)
    return q, s


@torch.no_grad()
def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, a.size(-1))
    ia = torch.topk(a, k=k, dim=-1).indices
    ib = torch.topk(b, k=k, dim=-1).indices
    eq = (ia.unsqueeze(-1) == ib.unsqueeze(-2))
    inter = eq.any(dim=-1).sum(dim=-1).float()
    return inter / float(k)


@torch.no_grad()
def spearman_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ra = torch.argsort(torch.argsort(a, dim=-1), dim=-1).float()
    rb = torch.argsort(torch.argsort(b, dim=-1), dim=-1).float()
    ra = ra - ra.mean(dim=-1, keepdim=True)
    rb = rb - rb.mean(dim=-1, keepdim=True)
    num = (ra * rb).sum(dim=-1)
    den = torch.sqrt((ra ** 2).sum(dim=-1) * (rb ** 2).sum(dim=-1)).clamp_min(1e-8)
    return num / den


@torch.no_grad()
def jensen_shannon(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=-1)
    kl_qm = (q * (q / m).log()).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


class GPT2TernaryAttentionHook:
    """
    Hook to replace GPT-2 attention with ternary version.

    Minimal surgery: only modifies Q·K^T computation, keeps V path and MLP unchanged.
    """

    def __init__(self, cfg: TernaryConfig, collect_metrics: bool = True):
        self.cfg = cfg
        self.collect_metrics = collect_metrics
        self.metrics: Dict[str, List[float]] = {
            "topk_overlap": [],
            "spearman": [],
            "js_div": [],
            "sparsity_q": [],
            "sparsity_k": [],
        }

    def __call__(self, module, args, output):
        """
        GPT2Attention forward hook.

        GPT2Attention.forward returns: (attn_output, present, attn_weights)
        We intercept and replace with ternary attention.
        """
        # Get the hidden states from args
        hidden_states = args[0]
        attention_mask = args[1] if len(args) > 1 else None

        B, T, C = hidden_states.shape
        num_heads = module.num_heads
        head_dim = module.head_dim

        # Compute Q, K, V using original projection (weights unchanged)
        qkv = module.c_attn(hidden_states)
        q, k, v = qkv.split(module.split_size, dim=2)

        # Reshape to [B, H, T, D]
        q = q.view(B, T, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, T, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, num_heads, head_dim).transpose(1, 2)

        # BASELINE: compute normal attention scores
        scores_baseline = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

        # TERNARY: compute ternary attention scores
        if self.cfg.mode == "qk":
            q_t, q_s = ternarize_vectors(q, tau=self.cfg.tau, scale_mode=self.cfg.scale)
            k_t, k_s = ternarize_vectors(k, tau=self.cfg.tau, scale_mode=self.cfg.scale)
            q_hat = q_t * q_s
            k_hat = k_t * k_s
            scores_ternary = torch.matmul(q_hat, k_hat.transpose(-2, -1)) / math.sqrt(head_dim)

            if self.collect_metrics:
                self.metrics["sparsity_q"].append((q_t == 0).float().mean().item())
                self.metrics["sparsity_k"].append((k_t == 0).float().mean().item())

        elif self.cfg.mode == "scores":
            q_sc, q_s = ternarize_scores(scores_baseline, tau=self.cfg.tau)
            scores_ternary = q_sc * q_s

            if self.collect_metrics:
                self.metrics["sparsity_q"].append((q_sc == 0).float().mean().item())
                self.metrics["sparsity_k"].append(0.0)  # N/A for scores mode

        # Apply causal mask
        if attention_mask is not None:
            scores_ternary = scores_ternary + attention_mask

        # Compute attention weights
        if self.cfg.use_topk_attn:
            k_eff = min(self.cfg.topk, scores_ternary.size(-1))
            idx = torch.topk(scores_ternary, k=k_eff, dim=-1).indices
            mask = torch.full_like(scores_ternary, float("-inf"))
            mask.scatter_(-1, idx, 0.0)
            attn_weights = F.softmax(scores_ternary + mask, dim=-1)
        else:
            attn_weights = F.softmax(scores_ternary, dim=-1)

        # Collect metrics comparing baseline vs ternary
        if self.collect_metrics:
            attn_baseline = F.softmax(scores_baseline + (attention_mask if attention_mask is not None else 0), dim=-1)

            self.metrics["topk_overlap"].append(
                topk_overlap(scores_baseline, scores_ternary, k=self.cfg.topk).mean().item()
            )
            self.metrics["spearman"].append(
                spearman_corr(scores_baseline, scores_ternary).mean().item()
            )
            self.metrics["js_div"].append(
                jensen_shannon(attn_baseline, attn_weights).mean().item()
            )

        # Apply dropout (if training)
        attn_weights = module.attn_dropout(attn_weights)

        # Compute output using ORIGINAL V (unchanged)
        attn_output = torch.matmul(attn_weights, v)

        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        attn_output = module.c_proj(attn_output)
        attn_output = module.resid_dropout(attn_output)

        # Return in same format as original
        # GPT2Attention returns (attn_output, present_key_value) or (attn_output, present_key_value, attn_weights)
        # We return just attn_output and let the original code handle the rest
        return (attn_output, None)

    def get_summary(self) -> Dict[str, float]:
        """Get mean metrics across all forward passes."""
        return {
            k: sum(v) / len(v) if v else 0.0
            for k, v in self.metrics.items()
        }

    def reset(self):
        """Reset collected metrics."""
        for v in self.metrics.values():
            v.clear()


def test_gpt2_with_hooks(
    model_name: str = "gpt2",
    text: str = "The capital of France is Paris, which is known for",
    layer_idx: int = 0,
    cfg: Optional[TernaryConfig] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, float]:
    """Test ternary attention on GPT-2 using hooks."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required. Install with: pip install transformers")
        return {}

    cfg = cfg or TernaryConfig()

    # Load model
    print(f"Loading {model_name}...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    # Create hook
    hook = GPT2TernaryAttentionHook(cfg, collect_metrics=True)

    # Register hook on specified layer
    handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt").to(device)

    # Forward pass (triggers hook)
    with torch.no_grad():
        outputs_ternary = model(**inputs)
        logits_ternary = outputs_ternary.logits

    # Remove hook and run baseline
    handle.remove()
    with torch.no_grad():
        outputs_baseline = model(**inputs)
        logits_baseline = outputs_baseline.logits

    # Compare outputs
    logit_cos = F.cosine_similarity(
        logits_ternary.flatten(1), logits_baseline.flatten(1), dim=-1
    ).mean().item()

    # Get predicted next token
    next_token_baseline = tokenizer.decode(logits_baseline[0, -1].argmax())
    next_token_ternary = tokenizer.decode(logits_ternary[0, -1].argmax())

    metrics = hook.get_summary()
    metrics["logit_cosine"] = logit_cos
    metrics["same_prediction"] = float(next_token_baseline == next_token_ternary)

    print(f"\n=== Layer {layer_idx} | mode={cfg.mode} tau={cfg.tau} scale={cfg.scale} ===")
    print(f"  topk_overlap:  {metrics['topk_overlap']:.4f}")
    print(f"  spearman:      {metrics['spearman']:.4f}")
    print(f"  js_div:        {metrics['js_div']:.4f}")
    print(f"  sparsity_q:    {metrics['sparsity_q']:.4f}")
    print(f"  logit_cosine:  {metrics['logit_cosine']:.4f}")
    print(f"  Baseline next: '{next_token_baseline}'")
    print(f"  Ternary next:  '{next_token_ternary}' {'✓' if metrics['same_prediction'] else '✗'}")

    return metrics


def test_all_layers(
    model_name: str = "gpt2",
    text: str = "The capital of France is Paris, which is known for",
    cfg: Optional[TernaryConfig] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Test ternary attention on all layers."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required. Install with: pip install transformers")
        return

    cfg = cfg or TernaryConfig()

    print(f"Loading {model_name}...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    n_layers = len(model.transformer.h)
    print(f"Testing {n_layers} layers with cfg: mode={cfg.mode}, tau={cfg.tau}, scale={cfg.scale}")
    print()

    # Get baseline output
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        baseline_out = model(**inputs)
        baseline_logits = baseline_out.logits
        baseline_token = tokenizer.decode(baseline_logits[0, -1].argmax())

    print(f"Input: {text}")
    print(f"Baseline next token: '{baseline_token}'")
    print()
    print(f"{'Layer':>5} | {'overlap':>8} | {'spearman':>8} | {'js_div':>8} | {'logit_cos':>9} | {'match':>5}")
    print("-" * 60)

    results = []
    for layer_idx in range(n_layers):
        hook = GPT2TernaryAttentionHook(cfg, collect_metrics=True)
        handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)

        with torch.no_grad():
            ternary_out = model(**inputs)
            ternary_logits = ternary_out.logits

        handle.remove()

        logit_cos = F.cosine_similarity(
            ternary_logits.flatten(1), baseline_logits.flatten(1), dim=-1
        ).mean().item()

        ternary_token = tokenizer.decode(ternary_logits[0, -1].argmax())
        match = ternary_token == baseline_token

        metrics = hook.get_summary()
        metrics["logit_cosine"] = logit_cos
        metrics["match"] = match
        metrics["layer"] = layer_idx
        results.append(metrics)

        print(f"{layer_idx:>5} | {metrics['topk_overlap']:>8.4f} | {metrics['spearman']:>8.4f} | "
              f"{metrics['js_div']:>8.4f} | {logit_cos:>9.4f} | {'✓' if match else '✗':>5}")

    print()
    print("Summary:")
    avg_overlap = sum(r["topk_overlap"] for r in results) / n_layers
    avg_spearman = sum(r["spearman"] for r in results) / n_layers
    avg_js = sum(r["js_div"] for r in results) / n_layers
    n_match = sum(r["match"] for r in results)

    print(f"  Avg topk_overlap: {avg_overlap:.4f}")
    print(f"  Avg spearman:     {avg_spearman:.4f}")
    print(f"  Avg js_div:       {avg_js:.4f}")
    print(f"  Layers matching:  {n_match}/{n_layers}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Test ternary attention with hooks")
    parser.add_argument("--model", type=str, default="gpt2", help="Model name")
    parser.add_argument("--text", type=str,
                        default="The capital of France is Paris, which is known for",
                        help="Input text")
    parser.add_argument("--layer", type=int, default=0, help="Layer index to test")
    parser.add_argument("--all-layers", action="store_true", help="Test all layers")
    parser.add_argument("--mode", type=str, default="qk", choices=["qk", "scores"])
    parser.add_argument("--tau", type=float, default=0.5, help="Threshold multiplier")
    parser.add_argument("--scale", type=str, default="per_vector",
                        choices=["per_vector", "per_head"])
    parser.add_argument("--topk", type=int, default=32, help="Top-k for metrics")
    parser.add_argument("--use-topk-attn", action="store_true",
                        help="Use top-k attention instead of softmax")
    parser.add_argument("--device", type=str, default=None, help="Device")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = TernaryConfig(
        mode=args.mode,
        tau=args.tau,
        scale=args.scale,
        topk=args.topk,
        use_topk_attn=args.use_topk_attn,
    )

    if args.all_layers:
        test_all_layers(args.model, args.text, cfg, device)
    else:
        test_gpt2_with_hooks(args.model, args.text, args.layer, cfg, device)


if __name__ == "__main__":
    main()
