#!/usr/bin/env python3
"""
Failure Mode Analysis for Ternary Attention

Tests the hypotheses:
A) Softmax + quantized scores is structurally unstable → Try top-k gating
B) Layer selection is wrong → Rollout-conditioned sensitivity
C) Collapse is token divergence → Test under teacher forcing
D) Quantization at wrong point → Audit pre/post mask

Usage:
    python failure_analysis.py --test softmax-vs-topk
    python failure_analysis.py --test teacher-forcing
    python failure_analysis.py --test audit-pipeline
    python failure_analysis.py --all
"""

import argparse
import math
from typing import Dict, List, Tuple
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TernaryConfig:
    mode: str = "qk"
    tau: float = 0.5
    scale: str = "per_vector"
    topk_gate: int = 0  # 0 = full softmax, >0 = top-k gating
    quantize_after_mask: bool = True  # Hypothesis D


def _per_vector_scale(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def ternarize_vectors(x: torch.Tensor, tau: float, scale_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if scale_mode == "per_vector":
        s = _per_vector_scale(x)
    else:
        s = x.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    thr = tau * s
    q = torch.zeros_like(x)
    q = torch.where(x >= thr, torch.ones_like(x), q)
    q = torch.where(x <= -thr, -torch.ones_like(x), q)
    return q, s


def ternarize_scores(scores: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row ternarization of score matrix."""
    eps = 1e-8
    s = scores.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
    thr = tau * s
    q = torch.zeros_like(scores)
    q = torch.where(scores >= thr, torch.ones_like(scores), q)
    q = torch.where(scores <= -thr, -torch.ones_like(scores), q)
    return q, s


class TernaryAttentionHook:
    """
    Flexible hook for testing different ternary attention strategies.
    """

    def __init__(self, layer_idx: int, cfg: TernaryConfig, enabled: bool = True):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.enabled = enabled
        self.metrics = {}

    def __call__(self, module, args, output):
        if not self.enabled:
            return output

        hidden_states = args[0]
        attention_mask = args[1] if len(args) > 1 else None

        B, T, C = hidden_states.shape
        num_heads = module.num_heads
        head_dim = module.head_dim

        # Compute Q, K, V
        qkv = module.c_attn(hidden_states)
        q, k, v = qkv.split(module.split_size, dim=2)

        q = q.view(B, T, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, T, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, num_heads, head_dim).transpose(1, 2)

        # Compute base scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

        # Hypothesis D: quantize before or after mask?
        if self.cfg.quantize_after_mask:
            # Apply mask first, then quantize
            if attention_mask is not None:
                scores = scores + attention_mask

            if self.cfg.mode == "qk":
                q_t, q_s = ternarize_vectors(q, self.cfg.tau, self.cfg.scale)
                k_t, k_s = ternarize_vectors(k, self.cfg.tau, self.cfg.scale)
                scores_t = torch.matmul(q_t * q_s, (k_t * k_s).transpose(-2, -1)) / math.sqrt(head_dim)
                if attention_mask is not None:
                    scores_t = scores_t + attention_mask
            else:
                q_sc, q_s = ternarize_scores(scores, self.cfg.tau)
                scores_t = q_sc * q_s
        else:
            # Quantize first, then apply mask
            if self.cfg.mode == "qk":
                q_t, q_s = ternarize_vectors(q, self.cfg.tau, self.cfg.scale)
                k_t, k_s = ternarize_vectors(k, self.cfg.tau, self.cfg.scale)
                scores_t = torch.matmul(q_t * q_s, (k_t * k_s).transpose(-2, -1)) / math.sqrt(head_dim)
            else:
                q_sc, q_s = ternarize_scores(scores, self.cfg.tau)
                scores_t = q_sc * q_s

            if attention_mask is not None:
                scores_t = scores_t + attention_mask

        # Hypothesis A: top-k gating vs full softmax
        if self.cfg.topk_gate > 0:
            # Top-k gating: only attend to top-k positions, uniform or softmax within
            k_eff = min(self.cfg.topk_gate, scores_t.size(-1))
            topk_vals, topk_idx = torch.topk(scores_t, k=k_eff, dim=-1)

            # Softmax only within top-k
            topk_attn = F.softmax(topk_vals, dim=-1)

            # Scatter back to full attention matrix
            attn_weights = torch.zeros_like(scores_t)
            attn_weights.scatter_(-1, topk_idx, topk_attn)
        else:
            # Full softmax (original, potentially unstable)
            attn_weights = F.softmax(scores_t, dim=-1)

        attn_weights = module.attn_dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        attn_output = module.c_proj(attn_output)
        attn_output = module.resid_dropout(attn_output)

        return (attn_output, None)


# =============================================================================
# Test A: Softmax vs Top-k Gating
# =============================================================================

def test_softmax_vs_topk(
    model_name: str = "gpt2",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Test if top-k gating is more stable than full softmax."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required")
        return

    print("=" * 70)
    print("TEST A: Softmax vs Top-k Gating")
    print("=" * 70)

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    prompt = "The capital of France is"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Baseline
    with torch.no_grad():
        baseline = model.generate(
            **inputs, max_new_tokens=30, do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    baseline_text = tokenizer.decode(baseline[0], skip_special_tokens=True)

    print(f"\nPrompt: '{prompt}'")
    print(f"Baseline: {baseline_text}")

    # Test different strategies
    strategies = [
        ("Full softmax", TernaryConfig(mode="qk", tau=0.5, topk_gate=0)),
        ("Top-8 gate", TernaryConfig(mode="qk", tau=0.5, topk_gate=8)),
        ("Top-16 gate", TernaryConfig(mode="qk", tau=0.5, topk_gate=16)),
        ("Top-32 gate", TernaryConfig(mode="qk", tau=0.5, topk_gate=32)),
    ]

    for name, cfg in strategies:
        # Apply hooks to all layers
        handles = []
        for layer_idx in range(len(model.transformer.h)):
            hook = TernaryAttentionHook(layer_idx, cfg, enabled=True)
            handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
            handles.append(handle)

        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=30, do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)

        for h in handles:
            h.remove()

        # Check for repetition
        words = text.split()
        unique_ratio = len(set(words)) / len(words) if words else 0
        is_repetitive = unique_ratio < 0.3

        print(f"\n{name}:")
        print(f"  Output: {text[:80]}...")
        print(f"  Unique word ratio: {unique_ratio:.2f} {'(REPETITIVE)' if is_repetitive else ''}")


# =============================================================================
# Test C: Teacher Forcing
# =============================================================================

def test_teacher_forcing(
    model_name: str = "gpt2",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Test if ternary attention is stable under teacher forcing."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required")
        return

    print("=" * 70)
    print("TEST C: Teacher Forcing Analysis")
    print("=" * 70)

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    # Use a fixed sequence for teacher forcing
    text = "The capital of France is Paris, which is known for the Eiffel Tower and fine cuisine."
    inputs = tokenizer(text, return_tensors="pt").to(device)

    print(f"\nTeacher forcing on: '{text}'")

    # Get baseline logits
    with torch.no_grad():
        baseline_out = model(**inputs)
        baseline_logits = baseline_out.logits

    # Test ternary under teacher forcing
    cfg = TernaryConfig(mode="qk", tau=0.5, topk_gate=0)

    handles = []
    for layer_idx in range(len(model.transformer.h)):
        hook = TernaryAttentionHook(layer_idx, cfg, enabled=True)
        handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
        handles.append(handle)

    with torch.no_grad():
        ternary_out = model(**inputs)
        ternary_logits = ternary_out.logits

    for h in handles:
        h.remove()

    # Compute metrics
    # 1. Logit cosine similarity per position
    cos_per_pos = F.cosine_similarity(baseline_logits, ternary_logits, dim=-1)

    # 2. KL divergence per position
    baseline_probs = F.softmax(baseline_logits, dim=-1)
    ternary_probs = F.softmax(ternary_logits, dim=-1)
    kl_per_pos = (baseline_probs * (baseline_probs.log() - ternary_probs.log())).sum(dim=-1)

    # 3. Top-1 accuracy
    baseline_preds = baseline_logits.argmax(dim=-1)
    ternary_preds = ternary_logits.argmax(dim=-1)
    top1_match = (baseline_preds == ternary_preds).float()

    print(f"\nTeacher Forcing Results:")
    print(f"  Mean logit cosine:  {cos_per_pos.mean().item():.4f}")
    print(f"  Min logit cosine:   {cos_per_pos.min().item():.4f}")
    print(f"  Mean KL divergence: {kl_per_pos.mean().item():.4f}")
    print(f"  Max KL divergence:  {kl_per_pos.max().item():.4f}")
    print(f"  Top-1 match rate:   {top1_match.mean().item():.2%}")

    # Position-wise analysis
    print(f"\nPer-position (first 10):")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    for i in range(min(10, len(tokens)-1)):
        pred_b = tokenizer.decode([baseline_preds[0, i].item()])
        pred_t = tokenizer.decode([ternary_preds[0, i].item()])
        match = "✓" if baseline_preds[0, i] == ternary_preds[0, i] else "✗"
        print(f"  {i:2d} '{tokens[i]:>12}' → baseline='{pred_b}' ternary='{pred_t}' {match} cos={cos_per_pos[0,i].item():.3f}")

    # Compare: is KL bounded under teacher forcing?
    if kl_per_pos.max().item() < 1.0:
        print("\n✓ KL is bounded under teacher forcing - collapse is due to token divergence (Hypothesis C confirmed)")
    else:
        print("\n✗ KL explodes even under teacher forcing - approximation itself is broken")


# =============================================================================
# Test D: Audit Pipeline (pre/post mask)
# =============================================================================

def test_audit_pipeline(
    model_name: str = "gpt2",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Audit quantization pipeline: pre-mask vs post-mask."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required")
        return

    print("=" * 70)
    print("TEST D: Quantization Pipeline Audit")
    print("=" * 70)

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    prompt = "The capital of France is"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    print(f"\nPrompt: '{prompt}'")

    # Baseline
    with torch.no_grad():
        baseline = model.generate(
            **inputs, max_new_tokens=20, do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    baseline_text = tokenizer.decode(baseline[0], skip_special_tokens=True)
    print(f"Baseline: {baseline_text}")

    # Test pre vs post mask
    variants = [
        ("Quantize AFTER mask", TernaryConfig(mode="qk", tau=0.5, quantize_after_mask=True)),
        ("Quantize BEFORE mask", TernaryConfig(mode="qk", tau=0.5, quantize_after_mask=False)),
        ("Scores mode, AFTER mask", TernaryConfig(mode="scores", tau=0.5, quantize_after_mask=True)),
        ("Scores mode, BEFORE mask", TernaryConfig(mode="scores", tau=0.5, quantize_after_mask=False)),
    ]

    for name, cfg in variants:
        handles = []
        for layer_idx in range(len(model.transformer.h)):
            hook = TernaryAttentionHook(layer_idx, cfg, enabled=True)
            handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
            handles.append(handle)

        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=20, do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)

        for h in handles:
            h.remove()

        words = text.split()
        unique_ratio = len(set(words)) / len(words) if words else 0

        print(f"\n{name}:")
        print(f"  Output: {text}")
        print(f"  Unique ratio: {unique_ratio:.2f}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Failure Mode Analysis")
    parser.add_argument("--test", type=str,
                        choices=["softmax-vs-topk", "teacher-forcing", "audit-pipeline"],
                        help="Specific test to run")
    parser.add_argument("--all", action="store_true", help="Run all tests")
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    if args.all or args.test == "softmax-vs-topk":
        test_softmax_vs_topk(args.model, device)
        print()

    if args.all or args.test == "teacher-forcing":
        test_teacher_forcing(args.model, device)
        print()

    if args.all or args.test == "audit-pipeline":
        test_audit_pipeline(args.model, device)
        print()


if __name__ == "__main__":
    main()
