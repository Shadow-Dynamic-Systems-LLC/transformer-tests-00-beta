#!/usr/bin/env python3
"""
Selective Ternary Attention: Apply ternary only to non-sensitive layers.

Strategy:
  1. Profile all layers to identify sensitive ones (low logit_cos)
  2. Apply ternary attention only to layers above threshold
  3. Keep sensitive layers in full precision

Usage:
    python selective_ternary.py --model gpt2
    python selective_ternary.py --model gpt2 --threshold 0.95
    python selective_ternary.py --model gpt2 --generate  # Test generation
"""

import argparse
import math
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class TernaryConfig:
    mode: str = "qk"
    tau: float = 0.5
    scale: str = "per_vector"
    topk: int = 8


@dataclass
class SelectiveConfig:
    """Configuration for selective ternary attention."""
    ternary_cfg: TernaryConfig = field(default_factory=TernaryConfig)
    sensitivity_threshold: float = 0.90  # Layers with logit_cos < this are "sensitive"
    skip_layers: Set[int] = field(default_factory=set)  # Manually skip these layers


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


class SelectiveTernaryHook:
    """
    Hook that applies ternary attention only to specified layers.
    """

    def __init__(
        self,
        layer_idx: int,
        cfg: TernaryConfig,
        enabled: bool = True,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.enabled = enabled
        self.call_count = 0

    def __call__(self, module, args, output):
        self.call_count += 1

        if not self.enabled:
            # Pass through unchanged
            return output

        # Get hidden states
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

        # Compute ternary scores
        if self.cfg.mode == "qk":
            q_t, q_s = ternarize_vectors(q, tau=self.cfg.tau, scale_mode=self.cfg.scale)
            k_t, k_s = ternarize_vectors(k, tau=self.cfg.tau, scale_mode=self.cfg.scale)
            q_hat = q_t * q_s
            k_hat = k_t * k_s
            scores = torch.matmul(q_hat, k_hat.transpose(-2, -1)) / math.sqrt(head_dim)
        else:
            scores_fp = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
            q_sc, q_s = ternarize_scores(scores_fp, tau=self.cfg.tau)
            scores = q_sc * q_s

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = module.attn_dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        attn_output = module.c_proj(attn_output)
        attn_output = module.resid_dropout(attn_output)

        return (attn_output, None)


def profile_layer_sensitivity(
    model,
    tokenizer,
    texts: List[str],
    cfg: TernaryConfig,
    device: str,
) -> Dict[int, float]:
    """
    Profile each layer's sensitivity to ternary attention.

    Returns dict mapping layer_idx -> avg logit_cos when that layer uses ternary.
    """
    n_layers = len(model.transformer.h)
    sensitivity = {}

    for layer_idx in range(n_layers):
        cos_scores = []

        for text in texts:
            inputs = tokenizer(text, return_tensors="pt").to(device)

            # Get baseline
            with torch.no_grad():
                baseline = model(**inputs).logits

            # Apply ternary to this layer only
            hook = SelectiveTernaryHook(layer_idx, cfg, enabled=True)
            handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)

            with torch.no_grad():
                ternary = model(**inputs).logits

            handle.remove()

            # Compute cosine similarity
            cos = F.cosine_similarity(
                baseline.flatten(1), ternary.flatten(1), dim=-1
            ).mean().item()
            cos_scores.append(cos)

        sensitivity[layer_idx] = sum(cos_scores) / len(cos_scores)

    return sensitivity


def apply_selective_ternary(
    model,
    sensitivity: Dict[int, float],
    cfg: SelectiveConfig,
) -> Tuple[List, Set[int], Set[int]]:
    """
    Apply ternary hooks to non-sensitive layers.

    Returns:
        - List of hook handles
        - Set of ternary layer indices
        - Set of skipped (FP) layer indices
    """
    handles = []
    ternary_layers = set()
    fp_layers = set()

    n_layers = len(model.transformer.h)

    for layer_idx in range(n_layers):
        # Check if manually skipped
        if layer_idx in cfg.skip_layers:
            fp_layers.add(layer_idx)
            continue

        # Check sensitivity
        if sensitivity.get(layer_idx, 0) < cfg.sensitivity_threshold:
            fp_layers.add(layer_idx)
            continue

        # Apply ternary
        hook = SelectiveTernaryHook(layer_idx, cfg.ternary_cfg, enabled=True)
        handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
        handles.append(handle)
        ternary_layers.add(layer_idx)

    return handles, ternary_layers, fp_layers


def test_selective_ternary(
    model_name: str = "gpt2",
    threshold: float = 0.90,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Test selective ternary attention."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required")
        return

    print("=" * 70)
    print("SELECTIVE TERNARY ATTENTION")
    print("=" * 70)

    # Load model
    print(f"Loading {model_name}...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    # Test texts for profiling
    profile_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "In machine learning, attention mechanisms allow models to focus on relevant parts.",
        "The capital of France is Paris, which is known for the Eiffel Tower.",
        "To be or not to be, that is the question.",
    ]

    # Long test text
    test_text = (
        "The quick brown fox jumps over the lazy dog. In the midst of chaos, "
        "there is also opportunity. To be or not to be, that is the question. "
        "Whether it is nobler in the mind to suffer the slings and arrows of "
        "outrageous fortune, or to take arms against a sea of troubles."
    )

    cfg = TernaryConfig(mode="qk", tau=0.5, scale="per_vector", topk=8)

    # Profile sensitivity
    print("\n--- Profiling Layer Sensitivity ---")
    sensitivity = profile_layer_sensitivity(model, tokenizer, profile_texts, cfg, device)

    print(f"\n{'Layer':>5} | {'LogitCos':>10} | {'Status':>12}")
    print("-" * 35)
    for layer_idx, cos in sorted(sensitivity.items()):
        status = "TERNARY" if cos >= threshold else "FP (sensitive)"
        print(f"{layer_idx:>5} | {cos:>10.4f} | {status:>12}")

    sensitive_layers = {l for l, c in sensitivity.items() if c < threshold}
    print(f"\nSensitive layers (cos < {threshold}): {sorted(sensitive_layers)}")

    # Apply selective ternary
    print("\n--- Applying Selective Ternary ---")
    sel_cfg = SelectiveConfig(
        ternary_cfg=cfg,
        sensitivity_threshold=threshold,
    )
    handles, ternary_layers, fp_layers = apply_selective_ternary(model, sensitivity, sel_cfg)

    print(f"Ternary layers: {sorted(ternary_layers)} ({len(ternary_layers)} layers)")
    print(f"FP layers:      {sorted(fp_layers)} ({len(fp_layers)} layers)")

    # Test with selective ternary
    print("\n--- Testing Selective Ternary ---")
    inputs = tokenizer(test_text, return_tensors="pt").to(device)

    # Baseline (remove hooks temporarily)
    for h in handles:
        h.remove()

    with torch.no_grad():
        baseline_logits = model(**inputs).logits
        baseline_token = tokenizer.decode(baseline_logits[0, -1].argmax())

    # Re-apply hooks
    handles, _, _ = apply_selective_ternary(model, sensitivity, sel_cfg)

    with torch.no_grad():
        selective_logits = model(**inputs).logits
        selective_token = tokenizer.decode(selective_logits[0, -1].argmax())

    # Also test full ternary (all layers)
    for h in handles:
        h.remove()

    full_handles = []
    for layer_idx in range(len(model.transformer.h)):
        hook = SelectiveTernaryHook(layer_idx, cfg, enabled=True)
        handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
        full_handles.append(handle)

    with torch.no_grad():
        full_ternary_logits = model(**inputs).logits
        full_ternary_token = tokenizer.decode(full_ternary_logits[0, -1].argmax())

    for h in full_handles:
        h.remove()

    # Compare
    selective_cos = F.cosine_similarity(
        baseline_logits.flatten(1), selective_logits.flatten(1), dim=-1
    ).mean().item()

    full_cos = F.cosine_similarity(
        baseline_logits.flatten(1), full_ternary_logits.flatten(1), dim=-1
    ).mean().item()

    print(f"\nInput: {test_text[:60]}...")
    print(f"\nBaseline next token:        '{baseline_token}'")
    print(f"Selective ternary token:    '{selective_token}' (cos={selective_cos:.4f}) {'✓' if baseline_token == selective_token else '✗'}")
    print(f"Full ternary token:         '{full_ternary_token}' (cos={full_cos:.4f}) {'✓' if baseline_token == full_ternary_token else '✗'}")

    # Cleanup
    for h in handles:
        h.remove()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Sensitive layers skipped: {sorted(fp_layers)}")
    print(f"  Ternary layers applied:   {len(ternary_layers)}/{len(model.transformer.h)}")
    print(f"  Selective logit cosine:   {selective_cos:.4f}")
    print(f"  Full ternary logit cos:   {full_cos:.4f}")
    print(f"  Improvement:              {selective_cos - full_cos:+.4f}")

    return {
        "sensitivity": sensitivity,
        "ternary_layers": ternary_layers,
        "fp_layers": fp_layers,
        "selective_cos": selective_cos,
        "full_cos": full_cos,
        "token_match": baseline_token == selective_token,
    }


def test_generation(
    model_name: str = "gpt2",
    threshold: float = 0.90,
    max_tokens: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Test generation quality with selective ternary."""
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers required")
        return

    print("=" * 70)
    print("GENERATION TEST: Selective vs Full Ternary")
    print("=" * 70)

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

    # Profile
    profile_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models process natural language.",
    ]
    cfg = TernaryConfig(mode="qk", tau=0.5)
    sensitivity = profile_layer_sensitivity(model, tokenizer, profile_texts, cfg, device)

    sensitive_layers = {l for l, c in sensitivity.items() if c < threshold}
    print(f"Sensitive layers: {sorted(sensitive_layers)}")

    # Test prompts
    prompts = [
        "The capital of France is",
        "In the year 2024,",
        "The best way to learn programming is",
    ]

    for prompt in prompts:
        print(f"\n--- Prompt: '{prompt}' ---")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        # Baseline
        with torch.no_grad():
            baseline_out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        baseline_text = tokenizer.decode(baseline_out[0], skip_special_tokens=True)

        # Selective ternary
        sel_cfg = SelectiveConfig(ternary_cfg=cfg, sensitivity_threshold=threshold)
        handles, ternary_layers, fp_layers = apply_selective_ternary(model, sensitivity, sel_cfg)

        with torch.no_grad():
            selective_out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        selective_text = tokenizer.decode(selective_out[0], skip_special_tokens=True)

        for h in handles:
            h.remove()

        # Full ternary
        full_handles = []
        for layer_idx in range(len(model.transformer.h)):
            hook = SelectiveTernaryHook(layer_idx, cfg, enabled=True)
            handle = model.transformer.h[layer_idx].attn.register_forward_hook(hook)
            full_handles.append(handle)

        with torch.no_grad():
            full_out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        full_text = tokenizer.decode(full_out[0], skip_special_tokens=True)

        for h in full_handles:
            h.remove()

        print(f"Baseline:  {baseline_text}")
        print(f"Selective: {selective_text}")
        print(f"Full:      {full_text}")

        # Check match
        baseline_match = baseline_text == selective_text
        full_match = baseline_text == full_text
        print(f"Selective matches baseline: {'✓' if baseline_match else '✗'}")
        print(f"Full matches baseline:      {'✓' if full_match else '✗'}")


def main():
    parser = argparse.ArgumentParser(description="Selective Ternary Attention")
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--threshold", type=float, default=0.90,
                        help="Sensitivity threshold (layers with cos < this stay FP)")
    parser.add_argument("--generate", action="store_true", help="Test generation")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.generate:
        test_generation(args.model, args.threshold, device=device)
    else:
        test_selective_ternary(args.model, args.threshold, device)


if __name__ == "__main__":
    main()
