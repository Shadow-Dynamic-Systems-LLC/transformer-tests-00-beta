#!/usr/bin/env python3
"""Held-out test of vector alpha on the contracted X @ W dimension."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
GPT2_WEIGHTS = ROOT / "experiments" / "03_real_gpt2"

PROJECTIONS = {
    "layer0_attn_out": "gpt2_layer0_c_proj.npy",
    "layer0_ffn_up": "gpt2_layer0_c_fc.npy",
    "layer5_attn_qkv": "gpt2_layer5_c_attn.npy",
}


@dataclass
class Result:
    projection: str
    calibration_seed: int
    input_channels: int
    output_channels: int
    scalar_alpha: float
    calibration_no_scale_rmse: float
    calibration_scalar_rmse: float
    calibration_vector_rmse: float
    heldout_no_scale_rmse: float
    heldout_scalar_rmse: float
    heldout_vector_rmse: float
    vector_vs_scalar_pct: float
    vector_alpha_mean: float
    vector_alpha_std: float
    vector_alpha_min: float
    vector_alpha_max: float


def quantize_per_tensor(x: np.ndarray, bits: int = 8) -> np.ndarray:
    qmax = 2 ** (bits - 1) - 1
    step = max(float(np.abs(x).max()), 1e-8) / qmax
    return np.round(x / step).clip(-qmax, qmax).astype(np.float32) * step


def scales_for(x_cal: np.ndarray, w: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.maximum(np.abs(x_cal).max(axis=0), 1e-8)
    b = np.maximum(np.abs(w).max(axis=1), 1e-8)
    return np.power(a / b, alpha).astype(np.float32)


def output_rmse(
    x: np.ndarray, w: np.ndarray, scales: np.ndarray
) -> float:
    x_scaled = x / scales[np.newaxis, :]
    w_scaled = w * scales[:, np.newaxis]
    estimate = quantize_per_tensor(x_scaled) @ quantize_per_tensor(w_scaled)
    truth = x @ w
    return float(np.sqrt(np.mean((truth - estimate) ** 2)))


def select_best_scalar(
    x_cal: np.ndarray, w: np.ndarray, candidates: np.ndarray
) -> tuple[float, float]:
    best_alpha = 0.0
    best_rmse = float("inf")
    for alpha in candidates:
        alpha_vec = np.full(w.shape[0], alpha, dtype=np.float32)
        rmse = output_rmse(x_cal, w, scales_for(x_cal, w, alpha_vec))
        if rmse < best_rmse:
            best_alpha = float(alpha)
            best_rmse = rmse
    return best_alpha, best_rmse


def optimize_vector(
    x_cal: np.ndarray,
    w: np.ndarray,
    candidates: np.ndarray,
    initial_alpha: float,
) -> tuple[np.ndarray, float]:
    """One deterministic coordinate sweep over contracted channels."""
    alpha = np.full(w.shape[0], initial_alpha, dtype=np.float32)
    for channel in range(w.shape[0]):
        best_value = float(alpha[channel])
        best_rmse = float("inf")
        for candidate in candidates:
            trial = alpha.copy()
            trial[channel] = candidate
            rmse = output_rmse(x_cal, w, scales_for(x_cal, w, trial))
            if rmse < best_rmse:
                best_value = float(candidate)
                best_rmse = rmse
        alpha[channel] = best_value
    final_rmse = output_rmse(x_cal, w, scales_for(x_cal, w, alpha))
    return alpha, final_rmse


def activation_batch(seed: int, rows: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, (rows, width)).astype(np.float32)


def deterministic_slice(
    w: np.ndarray, input_count: int | None, output_count: int | None
) -> np.ndarray:
    if input_count is not None and input_count < w.shape[0]:
        inputs = np.linspace(0, w.shape[0] - 1, input_count, dtype=int)
        w = w[inputs, :]
    if output_count is not None and output_count < w.shape[1]:
        outputs = np.linspace(0, w.shape[1] - 1, output_count, dtype=int)
        w = w[:, outputs]
    return np.ascontiguousarray(w, dtype=np.float32)


def evaluate_projection(
    name: str,
    w: np.ndarray,
    calibration_seed: int,
    evaluation_seeds: list[int],
    calibration_rows: int,
    evaluation_rows: int,
    candidates: np.ndarray,
) -> Result:
    x_cal = activation_batch(calibration_seed, calibration_rows, w.shape[0])
    no_scale = np.ones(w.shape[0], dtype=np.float32)

    scalar_alpha, scalar_cal_rmse = select_best_scalar(x_cal, w, candidates)
    vector_alpha, vector_cal_rmse = optimize_vector(
        x_cal, w, candidates, scalar_alpha
    )
    vector_scales = scales_for(x_cal, w, vector_alpha)
    scalar_scales = scales_for(
        x_cal, w, np.full(w.shape[0], scalar_alpha, dtype=np.float32)
    )

    no_scale_eval = []
    scalar_eval = []
    vector_eval = []
    for seed in evaluation_seeds:
        x_eval = activation_batch(seed, evaluation_rows, w.shape[0])
        no_scale_eval.append(output_rmse(x_eval, w, no_scale))
        scalar_eval.append(output_rmse(x_eval, w, scalar_scales))
        vector_eval.append(output_rmse(x_eval, w, vector_scales))

    heldout_no_scale = float(np.mean(no_scale_eval))
    heldout_scalar = float(np.mean(scalar_eval))
    heldout_vector = float(np.mean(vector_eval))
    improvement = (heldout_scalar - heldout_vector) / heldout_scalar * 100.0

    return Result(
        projection=name,
        calibration_seed=calibration_seed,
        input_channels=w.shape[0],
        output_channels=w.shape[1],
        scalar_alpha=scalar_alpha,
        calibration_no_scale_rmse=output_rmse(x_cal, w, no_scale),
        calibration_scalar_rmse=scalar_cal_rmse,
        calibration_vector_rmse=vector_cal_rmse,
        heldout_no_scale_rmse=heldout_no_scale,
        heldout_scalar_rmse=heldout_scalar,
        heldout_vector_rmse=heldout_vector,
        vector_vs_scalar_pct=improvement,
        vector_alpha_mean=float(vector_alpha.mean()),
        vector_alpha_std=float(vector_alpha.std()),
        vector_alpha_min=float(vector_alpha.min()),
        vector_alpha_max=float(vector_alpha.max()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-channels", type=int, default=64)
    parser.add_argument("--output-channels", type=int, default=256)
    parser.add_argument("--full-inputs", action="store_true")
    parser.add_argument("--full-outputs", action="store_true")
    parser.add_argument("--calibration-rows", type=int, default=64)
    parser.add_argument("--evaluation-rows", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    calibration_seeds = [41, 42, 43]
    candidates = np.linspace(0.0, 1.0, 11, dtype=np.float32)
    results: list[Result] = []

    input_count = None if args.full_inputs else args.input_channels
    output_count = None if args.full_outputs else args.output_channels

    for name, filename in PROJECTIONS.items():
        w = deterministic_slice(np.load(GPT2_WEIGHTS / filename), input_count, output_count)
        for calibration_seed in calibration_seeds:
            evaluation_seeds = [calibration_seed + 1000 + i for i in range(5)]
            print(f"{name}: calibration seed {calibration_seed}, shape={w.shape}")
            result = evaluate_projection(
                name,
                w,
                calibration_seed,
                evaluation_seeds,
                args.calibration_rows,
                args.evaluation_rows,
                candidates,
            )
            results.append(result)
            print(
                f"  scalar α={result.scalar_alpha:.1f}; "
                f"held-out vector vs scalar={result.vector_vs_scalar_pct:+.3f}%"
            )

    args.output.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    with (args.output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    improvements = np.array([r.vector_vs_scalar_pct for r in results])
    summary = {
        "protocol": {
            "calibration_seeds": calibration_seeds,
            "evaluation_seeds_per_calibration": 5,
            "alpha_candidates": candidates.tolist(),
            "calibration_rows": args.calibration_rows,
            "evaluation_rows": args.evaluation_rows,
            "input_channels": input_count,
            "output_channels": output_count,
        },
        "runs": len(results),
        "heldout_vector_vs_scalar_mean_pct": float(improvements.mean()),
        "heldout_vector_vs_scalar_median_pct": float(np.median(improvements)),
        "heldout_vector_vs_scalar_min_pct": float(improvements.min()),
        "heldout_vector_vs_scalar_max_pct": float(improvements.max()),
        "runs_vector_better": int((improvements > 0).sum()),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
