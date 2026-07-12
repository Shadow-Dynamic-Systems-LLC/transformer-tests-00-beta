# Experiment 01c Pilot Report — 2026-07-12

## Question

Does a per-input-channel alpha improve held-out output RMSE over the best
scalar alpha when scaling is applied product-preservingly along the contracted
dimension?

```text
(X D^-1) (D W) = X W
```

## Protocol

- Retained GPT-2 weights from three projections.
- Deterministic projection slices at three sizes.
- Three calibration seeds: 41, 42, and 43.
- Five disjoint held-out activation seeds per calibration seed.
- 64 calibration rows and 256 evaluation rows per held-out seed.
- Synthetic standard-normal activations.
- 8-bit per-tensor activation and weight grids.
- Scalar and vector alpha candidates from 0.0 through 1.0 in steps of 0.1.
- One deterministic coordinate sweep initialized at the best scalar alpha.
- Primary metric: held-out vector RMSE improvement over the best scalar alpha
  selected on the same calibration batch.

## Aggregate results

| Weight shape | Calibration gain, mean | Held-out gain, mean | Held-out median | Range | Vector wins |
|---|---:|---:|---:|---:|---:|
| 64 × 256 | 4.98% | 2.86% | 3.30% | −0.13% to 6.74% | 7/9 |
| 128 × 512 | 6.86% | 3.76% | 2.99% | −1.07% to 14.54% | 8/9 |
| 768 × 256 | 15.92% | **−8.07%** | **−6.18%** | −17.90% to 2.64% | **1/9** |

For the full 768-channel contracted dimension, mean held-out results by
projection were:

| Projection | Mean vector improvement over scalar |
|---|---:|
| Layer 0 attention output | −0.50% |
| Layer 0 FFN up | −10.00% |
| Layer 5 attention QKV | −13.71% |

## Outcome

The small-slice pilots produced a positive held-out signal, but that signal did
not survive restoration of the full contracted input dimension. With 768
independently selected alpha values and 64 calibration samples, calibration
gain increased while held-out performance became worse. This is evidence of
calibration overfitting under the tested protocol.

Experiment 01c therefore does not establish a full-vector-alpha advantage over
the best scalar alpha. A dimensionality experiment whose premise is that the
full vector already works is not warranted by these results.

Grouped, regularized, or otherwise lower-capacity contracted-channel alpha may
still be a testable new hypothesis. Such a study should be framed as an
overfitting/capacity investigation and should include calibration-set-size
curves; it is not a continuation of a validated vector-alpha result.

## Limitations

- Activations are synthetic rather than captured from model inference.
- Only three retained projections were tested.
- Projection output columns were deterministically subsampled.
- The optimizer performs one greedy coordinate sweep on a coarse alpha grid.
- No statistical uncertainty interval is claimed from nine dependent runs.

