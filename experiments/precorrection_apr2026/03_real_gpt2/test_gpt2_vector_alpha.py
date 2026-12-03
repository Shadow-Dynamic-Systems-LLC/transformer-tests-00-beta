#!/usr/bin/env python3
"""SQ-Split vs SQ-Unified comparison harness.

Config-driven: one script, works for GPT-2 (pre-dumped .npy weights)
and bitnet-b1.58-2B-4T (live HF transformers load + activation capture
on calibration corpus). Implements both scaling laws from SDS-QNT §6:

    SQ-Split:   s_j = A_j^α / B_j^(1-α)
    SQ-Unified: s_j = (A_j / B_j)^α

Usage:
    python test_gpt2_vector_alpha.py                       # legacy GPT-2 default
    python test_gpt2_vector_alpha.py --config <file.yaml>  # explicit config

See configs/*.yaml for schema.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# Force unbuffered stdout so progress prints flush to file in real time when
# this script is invoked with shell redirection (the common case).
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

try:
    import yaml
except ImportError:  # legacy-mode fallback; yaml only needed when --config is used
    yaml = None

# torch / transformers / datasets are imported lazily — only the bitnet /
# "live" mode path needs them.


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class LayerSpec:
    """A single weight matrix to test."""
    name: str
    description: str
    # For prepared mode: relative path to .npy file
    npy_path: Optional[str] = None
    expected_shape: Optional[tuple[int, int]] = None
    # For live mode: dotted attribute path into the model
    module_path: Optional[str] = None  # e.g. "model.layers.0.mlp.up_proj"


@dataclass
class ExperimentConfig:
    name: str
    mode: str  # "prepared" | "live"
    output_prefix: str

    # prepared mode
    weights_dir: Optional[str] = None

    # live mode
    model_path: Optional[str] = None
    dtype: str = "float32"
    device: str = "cuda"
    calibration_corpora: list[str] = field(default_factory=list)  # e.g. ["wikitext2", "redpajama"]
    calibration_samples: int = 32  # per corpus
    calibration_seq_len: int = 512

    # shared
    layers: list[LayerSpec] = field(default_factory=list)
    quant_bits: int = 8
    weight_quant_bits: Optional[int] = None  # if None, same as quant_bits; for ternary, set to 2-bit int path
    batch_size: int = 128
    alpha_candidates: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    scaling_laws: list[str] = field(default_factory=lambda: ["split", "unified"])

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        if yaml is None:
            raise RuntimeError("pyyaml not installed; pip install pyyaml")
        with open(path) as f:
            data = yaml.safe_load(f)
        layers = [LayerSpec(**l) for l in data.pop("layers", [])]
        return cls(layers=layers, **data)

    @classmethod
    def legacy_gpt2_default(cls) -> "ExperimentConfig":
        """Reproduce the pre-refactor behavior when run with no --config."""
        return cls(
            name="gpt2-small-legacy",
            mode="prepared",
            output_prefix="gpt2",
            weights_dir=str(Path(__file__).parent),
            layers=[
                LayerSpec("layer0_c_proj", "Layer 0 Attention Output", "gpt2_layer0_c_proj.npy", (768, 768)),
                LayerSpec("layer0_c_fc", "Layer 0 FFN Up-Projection", "gpt2_layer0_c_fc.npy", (768, 3072)),
                LayerSpec("layer5_c_attn", "Layer 5 Attention QKV", "gpt2_layer5_c_attn.npy", (768, 2304)),
                LayerSpec("layer5_c_fc", "Layer 5 FFN Up-Projection", "gpt2_layer5_c_fc.npy", (768, 3072)),
                LayerSpec("layer11_c_attn", "Layer 11 (Final) Attention QKV", "gpt2_layer11_c_attn.npy", (768, 2304)),
                LayerSpec("layer11_c_fc", "Layer 11 (Final) FFN Up-Projection", "gpt2_layer11_c_fc.npy", (768, 3072)),
            ],
        )


# ---------------------------------------------------------------------------
# Quantization + scaling laws
# ---------------------------------------------------------------------------

def uniform_symmetric_quantize(x: np.ndarray, bits: int = 8) -> np.ndarray:
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(x).max() / qmax
    if scale == 0:
        scale = 1e-8
    x_q = np.round(x / scale).clip(-qmax, qmax).astype(np.int32)
    return x_q.astype(np.float32) * scale


def _quantize_torch(x, bits: int = 8):
    """Torch equivalent of uniform_symmetric_quantize, kept on x's device."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    scale = torch.where(scale == 0, torch.tensor(1e-8, device=x.device, dtype=x.dtype), scale)
    x_q = torch.round(x / scale).clamp(-qmax, qmax)
    return x_q * scale


def ternary_quantize(w: np.ndarray, threshold_factor: float = 0.7) -> np.ndarray:
    """SDS-QNT §8.1 Ternary-A: absmean-scaled with clip to {-1, 0, 1}."""
    s = np.abs(w).mean()
    if s == 0:
        s = 1e-8
    threshold = threshold_factor * s
    w_ternary = np.where(np.abs(w) < threshold, 0.0, np.sign(w)).astype(np.float32)
    return w_ternary * s


def apply_scaling(x: np.ndarray, w: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply per-output-channel scale factor: X' = X / s (broadcast input-dim),
    W' = W * s. Preserves X'W' ≡ XW up to quantization."""
    # For Y = XW where X: (B, d_in), W: (d_in, d_out), Y: (B, d_out)
    # Per-output-channel scaling: weight column j scales by s_j.
    # Matching activation scaling: X has no output-channel axis; the scaling
    # law treats activations as having a global (or per-channel) magnitude A.
    # For vector-α per-output-channel, we scale each W column by s_j and do
    # NOT scale X (the existing script's convention, matches SmoothQuant
    # when A is activation-max per-input-channel; here A is global).
    w_scaled = w * scales[np.newaxis, :]
    return x, w_scaled


def calculate_mse(x: np.ndarray, w: np.ndarray, scales: np.ndarray, bits: int = 8) -> float:
    """Quantize both tensors post-scaling, reconstruct matmul, return RMSE."""
    x_s, w_s = apply_scaling(x, w, scales)
    x_q = uniform_symmetric_quantize(x_s, bits=bits)
    w_q = uniform_symmetric_quantize(w_s, bits=bits)
    original = x @ w
    quantized = x_q @ w_q
    return float(np.sqrt(np.mean((original - quantized) ** 2)))


def sq_split_scale(a_global: float, b_per_output: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """s_j = A_j^α / B_j^(1-α). A_j here is global activation max; per-spec §6.1."""
    if np.isscalar(alpha):
        alpha = np.full_like(b_per_output, alpha)
    # Guard zeros
    b_safe = np.where(b_per_output > 0, b_per_output, 1e-8)
    return (a_global ** alpha) / (b_safe ** (1 - alpha))


def sq_unified_scale(a_global: float, b_per_output: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """s_j = (A_j / B_j)^α; per-spec §6.2."""
    if np.isscalar(alpha):
        alpha = np.full_like(b_per_output, alpha)
    b_safe = np.where(b_per_output > 0, b_per_output, 1e-8)
    return (a_global / b_safe) ** alpha


SCALING_LAWS = {"split": sq_split_scale, "unified": sq_unified_scale}


# ---------------------------------------------------------------------------
# Alpha sweep + optimization
# ---------------------------------------------------------------------------

def test_scalar_alpha(x: np.ndarray, w: np.ndarray, alpha: float, law: str, bits: int) -> float:
    a_global = float(np.abs(x).max())
    b_per_output = np.abs(w).max(axis=0)
    scales = SCALING_LAWS[law](a_global, b_per_output, alpha)
    return calculate_mse(x, w, scales, bits=bits)


def optimize_vector_alpha(
    x: np.ndarray,
    w: np.ndarray,
    law: str,
    bits: int,
    candidates: list[float],
    device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Per-channel α optimization. Uses torch on GPU when available.

    Per layer the (x, w) tensors are moved to GPU once. The reference matmul
    `original = x @ w` is computed once. The activation quantization `x_q` is
    computed once (independent of scales). Per channel, we sweep K=len(candidates)
    α values; only column j of the scaled weight differs across them, so we
    update column j and reuse the rest. Each candidate evaluation reduces to
    one (n_tokens × n_out) matmul on GPU — fast.

    Falls back to numpy on CPU if torch import fails.
    """
    try:
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        return _optimize_vector_alpha_torch(x, w, law, bits, candidates, device)
    except ImportError:
        return _optimize_vector_alpha_numpy(x, w, law, bits, candidates)


def _optimize_vector_alpha_torch(
    x_np: np.ndarray,
    w_np: np.ndarray,
    law: str,
    bits: int,
    candidates: list[float],
    device: str,
) -> tuple[np.ndarray, float]:
    import torch

    x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=device, dtype=torch.float32)
    w = torch.from_numpy(np.ascontiguousarray(w_np)).to(device=device, dtype=torch.float32)
    n_outputs = w.shape[1]
    a_global = x.abs().max()
    b_per_output = w.abs().amax(dim=0)  # (n_out,)
    b_safe = torch.where(b_per_output > 0, b_per_output, torch.tensor(1e-8, device=device))

    # Reference output and quantized activations are stable across the sweep —
    # compute once.
    original = x @ w
    x_q = _quantize_torch(x, bits=bits)

    best_alpha = torch.full((n_outputs,), 0.5, device=device)
    cand = torch.tensor(candidates, device=device, dtype=torch.float32)  # (K,)
    K = cand.shape[0]

    if law == "split":
        scale_for_alpha = lambda alpha_vec: (a_global ** alpha_vec) / (b_safe ** (1.0 - alpha_vec))
    elif law == "unified":
        scale_for_alpha = lambda alpha_vec: (a_global / b_safe) ** alpha_vec
    else:
        raise ValueError(f"unknown scaling law: {law}")

    # Pre-compute the per-channel candidate matrix scaled to b_per_output —
    # i.e. for each (j, k), the scale that goes into column j when we pick
    # candidate k. This is shape (n_outputs, K).
    if law == "split":
        col_candidate_scales = (a_global ** cand) / (b_safe.unsqueeze(1) ** (1.0 - cand))
    else:
        col_candidate_scales = (a_global / b_safe.unsqueeze(1)) ** cand
    # col_candidate_scales[j, k] = scale to apply at column j when α_j = candidate[k]

    # Maintain the running scaled weight matrix W' = W * diag(s_current), plus
    # its quantized form. Updating one channel only touches one column, so the
    # incremental cost per channel is O(n_tokens) in the matmul correction.
    s_current = scale_for_alpha(best_alpha)
    w_scaled = w * s_current.unsqueeze(0)  # (d_in, d_out)
    # Note on quantization: the per-tensor scale of w_q is determined by the
    # max abs of w_scaled. As columns mutate, this max can shift. We re-quantize
    # the full matrix per candidate; that's cheaper than it sounds because
    # quantization is one elementwise pass.

    for j in range(n_outputs):
        # Backup current column j so we can restore after probing all K.
        col_orig = w_scaled[:, j].clone()

        best_mse = float("inf")
        best_k = 0
        for k in range(K):
            # Set column j to its candidate-k scaled version.
            w_scaled[:, j] = w[:, j] * col_candidate_scales[j, k]
            w_q = _quantize_torch(w_scaled, bits=bits)
            quantized = x_q @ w_q
            diff = original - quantized
            mse = (diff * diff).mean().sqrt().item()
            if mse < best_mse:
                best_mse = mse
                best_k = k

        # Commit best candidate for column j.
        best_alpha[j] = cand[best_k]
        w_scaled[:, j] = w[:, j] * col_candidate_scales[j, best_k]

        if (j + 1) % 500 == 0:
            print(f"    Progress: {j+1}/{n_outputs} channels ({law})")

    # Final MSE with committed column scales.
    w_q = _quantize_torch(w_scaled, bits=bits)
    final_mse = float(((original - x_q @ w_q) ** 2).mean().sqrt().item())

    best_alpha_np = best_alpha.cpu().numpy()
    # Free GPU memory before next layer.
    del x, w, original, x_q, w_scaled, b_safe, b_per_output, col_candidate_scales, s_current
    if device == "cuda":
        torch.cuda.empty_cache()
    return best_alpha_np, final_mse


def _optimize_vector_alpha_numpy(
    x: np.ndarray,
    w: np.ndarray,
    law: str,
    bits: int,
    candidates: list[float],
) -> tuple[np.ndarray, float]:
    """Numpy CPU fallback — original implementation. Slow on big layers."""
    n_outputs = w.shape[1]
    best_alpha = np.full(n_outputs, 0.5)
    a_global = float(np.abs(x).max())
    b_per_output = np.abs(w).max(axis=0)
    scale_fn = SCALING_LAWS[law]

    for j in range(n_outputs):
        best_mse = float("inf")
        best_alpha_j = 0.5
        for alpha in candidates:
            test_alpha = best_alpha.copy()
            test_alpha[j] = alpha
            scales = scale_fn(a_global, b_per_output, test_alpha)
            mse = calculate_mse(x, w, scales, bits=bits)
            if mse < best_mse:
                best_mse = mse
                best_alpha_j = alpha
        best_alpha[j] = best_alpha_j
        if (j + 1) % 500 == 0:
            print(f"    Progress: {j+1}/{n_outputs} channels ({law})")

    scales = scale_fn(a_global, b_per_output, best_alpha)
    final_mse = calculate_mse(x, w, scales, bits=bits)
    return best_alpha, final_mse


# ---------------------------------------------------------------------------
# Weight + activation loading
# ---------------------------------------------------------------------------

def load_prepared(cfg: ExperimentConfig, layer: LayerSpec) -> tuple[np.ndarray, np.ndarray]:
    """Legacy path: weights from .npy, activations synthesized."""
    assert cfg.weights_dir is not None and layer.npy_path is not None
    w = np.load(Path(cfg.weights_dir) / layer.npy_path)
    if layer.expected_shape and w.shape != tuple(layer.expected_shape):
        print(f"  Transposing {layer.name}: {w.shape} -> {layer.expected_shape}")
        w = w.T
    # Synthetic activations — matches pre-refactor behavior.
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(cfg.batch_size, w.shape[0])).astype(np.float32)
    return x, w


def load_live(cfg: ExperimentConfig) -> dict:
    """Load model + run calibration forward pass; return per-layer
    {weight, activation_max_abs} dict keyed by layer.name."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(cfg.dtype, torch.float32)

    print(f"[live] loading tokenizer from {cfg.model_path}")
    tok = AutoTokenizer.from_pretrained(cfg.model_path)
    print(f"[live] loading model (dtype={cfg.dtype}, device={cfg.device}) — this can take a minute")
    model = AutoModelForCausalLM.from_pretrained(cfg.model_path, dtype=dtype, device_map=cfg.device)
    model.eval()
    print(f"[live] model loaded; {len(model.model.layers) if hasattr(model, 'model') else '?'} layers")

    # Resolve each target module + capture its weight.
    # nn.Linear stores (d_out, d_in) — we transpose to (d_in, d_out).
    # Conv1D (GPT-2 family) stores (d_in, d_out) directly — no transpose.
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:
        Conv1D = type(None)  # placeholder; isinstance checks will be False

    targets = {}
    for layer in cfg.layers:
        assert layer.module_path, f"{layer.name} missing module_path"
        mod = model
        for part in layer.module_path.split("."):
            mod = getattr(mod, part)
        w = mod.weight.detach().cpu().float().numpy()
        if isinstance(mod, Conv1D):
            pass  # weight is (d_in, d_out) already
        elif w.ndim == 2:
            w = w.T  # Linear: (d_out, d_in) -> (d_in, d_out)
        targets[layer.name] = {"module": mod, "weight": w, "act_max_stream": []}

    # Register hooks to capture input-tensor activations per target module.
    handles = []
    for name, info in targets.items():
        def make_hook(n):
            def hook(module, inputs, output):
                x = inputs[0].detach()
                # Flatten to (tokens, d_in)
                x_flat = x.reshape(-1, x.shape[-1]).cpu().float().numpy()
                targets[n]["act_max_stream"].append(x_flat)
            return hook
        h = info["module"].register_forward_hook(make_hook(name))
        handles.append(h)

    # Load calibration text.
    calib_texts = load_calibration_texts(cfg.calibration_corpora, cfg.calibration_samples)
    print(f"[live] running {len(calib_texts)} calibration samples")

    with torch.inference_mode():
        for i, text in enumerate(calib_texts):
            enc = tok(text, return_tensors="pt", truncation=True, max_length=cfg.calibration_seq_len)
            enc = {k: v.to(cfg.device) for k, v in enc.items()}
            _ = model(**enc)
            if (i + 1) % 8 == 0:
                print(f"  calibration {i+1}/{len(calib_texts)}")

    for h in handles:
        h.remove()

    # Aggregate activations per target.
    for name, info in targets.items():
        all_x = np.concatenate(info["act_max_stream"], axis=0)  # (total_tokens, d_in)
        info["activations"] = all_x
        del info["act_max_stream"]
        print(f"  {name}: aggregated {all_x.shape} activations")

    del model
    if cfg.device == "cuda":
        import torch
        torch.cuda.empty_cache()

    return targets


def load_calibration_texts(corpora: list[str], n_samples: int) -> list[str]:
    """Fetch n_samples from each named corpus; concat, dedupe, return."""
    texts: list[str] = []
    for name in corpora:
        if name == "wikitext2":
            texts.extend(_load_wikitext2(n_samples))
        elif name == "c4":
            texts.extend(_load_c4(n_samples))
        else:
            print(f"[calibration] WARN: unknown corpus '{name}', skipping")
    # Dedupe preserving order
    seen = set()
    unique = []
    for t in texts:
        if t not in seen and t.strip():
            seen.add(t)
            unique.append(t)
    return unique


def _load_wikitext2(n: int) -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [t for t in ds["text"] if len(t) > 200]  # skip empty/headers
    return texts[:n]


def _load_c4(n: int) -> list[str]:
    """C4 (allenai/c4 'en' split) — canonical calibration corpus for SmoothQuant,
    GPTQ, and most modern quant work. Web-crawl distribution; complements
    wikitext's encyclopedic distribution."""
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    texts: list[str] = []
    for record in ds:
        t = record.get("text", "")
        if len(t) > 200:
            texts.append(t)
        if len(texts) >= n:
            break
    return texts


# ---------------------------------------------------------------------------
# Main comparison loop
# ---------------------------------------------------------------------------

def run_comparison(cfg: ExperimentConfig) -> list[dict]:
    """For each layer × scaling law, compute scalar@α=0.5 MSE, vector-α MSE,
    α distribution stats. Return a list of per-row result dicts."""
    all_data: dict = {}
    if cfg.mode == "prepared":
        for layer in cfg.layers:
            x, w = load_prepared(cfg, layer)
            all_data[layer.name] = {"x": x, "w": w, "description": layer.description}
    elif cfg.mode == "live":
        live = load_live(cfg)
        for layer in cfg.layers:
            all_data[layer.name] = {
                "x": live[layer.name]["activations"],
                "w": live[layer.name]["weight"],
                "description": layer.description,
            }
    else:
        raise ValueError(f"unknown mode: {cfg.mode}")

    results = []
    for layer in cfg.layers:
        d = all_data[layer.name]
        x, w = d["x"], d["w"]
        print(f"\n{'=' * 70}\nLayer: {d['description']}   shape: {w.shape}\n{'=' * 70}")

        row = {
            "layer": d["description"],
            "name": layer.name,
            "shape": f"{w.shape[0]}x{w.shape[1]}",
            "n_tokens": x.shape[0],
        }
        for law in cfg.scaling_laws:
            print(f"\n-- scaling law: SQ-{law.capitalize()} --")
            mse_scalar = test_scalar_alpha(x, w, alpha=0.5, law=law, bits=cfg.quant_bits)
            print(f"  scalar α=0.5 → MSE {mse_scalar:.6f}")
            alpha_vec, mse_vector = optimize_vector_alpha(x, w, law, cfg.quant_bits, cfg.alpha_candidates)
            improvement = (mse_scalar - mse_vector) / mse_scalar * 100.0 if mse_scalar > 0 else 0.0
            print(f"  vector-α      → MSE {mse_vector:.6f} (improvement {improvement:.1f}%)")
            print(f"  α stats: mean={alpha_vec.mean():.3f} std={alpha_vec.std():.3f} "
                  f"min={alpha_vec.min():.3f} max={alpha_vec.max():.3f}")
            row[f"mse_scalar_{law}"] = mse_scalar
            row[f"mse_vector_{law}"] = mse_vector
            row[f"improvement_pct_{law}"] = improvement
            row[f"alpha_mean_{law}"] = float(alpha_vec.mean())
            row[f"alpha_std_{law}"] = float(alpha_vec.std())

            # Per-channel CSV
            out_file = f"{cfg.output_prefix}_{layer.name}_vector_alpha_{law}.csv"
            out_path = Path(__file__).parent / out_file
            b_per_output = np.abs(w).max(axis=0)
            a_global = float(np.abs(x).max())
            with open(out_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["channel", "weight_max", "ab_ratio", "optimal_alpha"])
                for j in range(len(alpha_vec)):
                    writer.writerow([j, b_per_output[j], a_global / max(b_per_output[j], 1e-8), alpha_vec[j]])

        # Split vs Unified head-to-head summary
        if "split" in cfg.scaling_laws and "unified" in cfg.scaling_laws:
            advantage = row["mse_vector_split"] / max(row["mse_vector_unified"], 1e-12)
            row["split_vs_unified_ratio"] = advantage  # < 1 means Split wins
            winner = "SQ-Split" if advantage < 1 else "SQ-Unified" if advantage > 1 else "tie"
            print(f"\n  >> SQ-Split / SQ-Unified ratio at vector-α: {advantage:.4f}  (winner: {winner})")

        results.append(row)

    # Summary CSV
    summary_path = Path(__file__).parent / f"{cfg.output_prefix}_sq_comparison_results.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✓ Summary saved: {summary_path}")
    return results


def print_verdict(results: list[dict], scaling_laws: list[str]) -> None:
    if not results:
        return
    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for law in scaling_laws:
        key = f"improvement_pct_{law}"
        avg = np.mean([r[key] for r in results])
        mn = min(r[key] for r in results)
        mx = max(r[key] for r in results)
        print(f"SQ-{law.capitalize():8}: avg improvement {avg:.1f}% (range {mn:.1f}% to {mx:.1f}%)")

    if "split" in scaling_laws and "unified" in scaling_laws:
        ratios = [r["split_vs_unified_ratio"] for r in results]
        split_wins = sum(1 for r in ratios if r < 1)
        unified_wins = sum(1 for r in ratios if r > 1)
        print(f"\nSQ-Split wins on {split_wins}/{len(ratios)} layers; SQ-Unified wins on {unified_wins}")
        print(f"Geometric mean ratio (Split/Unified): {float(np.exp(np.mean(np.log(ratios)))):.4f}")
        print("  < 1.0 = SQ-Split gives lower MSE, > 1.0 = SQ-Unified wins")


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="SQ-Split vs SQ-Unified comparison")
    ap.add_argument("--config", type=str, default=None,
                    help="YAML config path. If omitted, runs the legacy GPT-2 default.")
    args = ap.parse_args()

    if args.config:
        cfg = ExperimentConfig.from_yaml(args.config)
        print(f"Loaded config: {cfg.name} (mode={cfg.mode})")
    else:
        cfg = ExperimentConfig.legacy_gpt2_default()
        print(f"No --config given; using legacy default: {cfg.name}")

    results = run_comparison(cfg)
    print_verdict(results, cfg.scaling_laws)


if __name__ == "__main__":
    main()
