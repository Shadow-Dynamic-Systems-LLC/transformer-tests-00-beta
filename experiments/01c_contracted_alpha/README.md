# Experiment 01c: Contracted-Channel Alpha

This experiment tests product-preserving SmoothQuant-style scaling along the
contracted dimension of `X @ W`:

```text
(X D^-1) (D W) = X W
```

`D` contains one scale per input channel. The experiment compares no scaling,
the best scalar alpha selected on calibration activations, and a per-input-
channel vector alpha optimized by a deterministic coordinate sweep.

The initial protocol is a bounded real-weight pilot:

- deterministic 64-input by 256-output slices from three retained GPT-2
  projections;
- three calibration seeds;
- five held-out activation seeds per calibration seed;
- 8-bit per-tensor activation and weight grids;
- output RMSE as the calibration and evaluation metric.

The primary decision criterion is held-out vector-alpha RMSE relative to the
best scalar alpha selected on the same calibration data. Calibration-only
gains are not treated as evidence.

Run from this directory:

```bash
../../python/.venv/bin/python run.py
```

Use `--full-inputs --full-outputs` only for a deliberately budgeted full-size
run; coordinate search cost grows quickly with projection size.

