# Alpha Experiment Rerun — 2026-07-11

## Scope

Rerun performed from commit `f1c38cb` after the corrected shared-weight-grid
objective was committed. Historical CSV files in the repository were not
overwritten. New run artifacts were written under
`/tmp/trinary-alpha-rerun/` with NumPy seed 42.

The values called `mse` by the Experiment 03 script are RMSE: the script takes
the square root of mean squared error before reporting and exporting them.

## Experiment 03: GPT-2 weights

| Projection | Scalar α=0.5 RMSE | Vector α RMSE | Improvement | Mean α | α range |
|---|---:|---:|---:|---:|---:|
| Layer 0 attention output | 0.082426 | 0.057253 | 30.5% | 0.881 | 0.1–0.9 |
| Layer 0 FFN up | 0.108315 | 0.055099 | 49.1% | 0.989 | 0.2–1.0 |
| Layer 5 attention QKV | 0.061446 | 0.048491 | 21.1% | 0.687 | 0.4–0.8 |
| Layer 5 FFN up | 0.067275 | 0.045396 | 32.5% | 0.789 | 0.4–0.8 |
| Layer 11 attention QKV | 0.077128 | 0.052744 | 31.6% | 0.786 | 0.4–0.8 |
| Layer 11 FFN up | 0.070821 | 0.049507 | 30.1% | 0.781 | 0.2–0.8 |

The unweighted mean of the six per-projection improvement percentages is
32.5%, with a range of 21.1% to 49.1%. Weighting each projection by its output
channel count gives 33.45%. All 14,592 optimized channels had α greater than
zero. The historical claims of 97.1% average improvement and 99.97% of
channels selecting α=0 are not reproduced by the corrected objective and are
withdrawn.

This run uses retained GPT-2 weights and synthetic Gaussian activations. It
supports a narrower claim: coordinate-optimized per-output-channel alpha
reduced RMSE relative to scalar α=0.5 for these six projections under the
chosen shared-weight-grid formulation. It does not establish generalization
to real activation distributions, other models, or other grid-sharing
schemes.

### Alpha=1 ceiling control

A subsequent control compared the coordinate-search result with α=1 for every
channel, using the same retained weights and seed-42 activation sequence. In
this Experiment 03 formulation, the quantization grid is derived from the
maximum of the *scaled* weight matrix. At α=1, every scaled column has maximum
`A`, and dividing the shared grid step back by `s_j = A/B_j` gives the direct
per-channel weight step `B_j/qmax`. Thus all-α=1 is analytically equivalent to
standard per-output-channel weight quantization and is a ceiling for the
no-clipping, own-max grid used here.

| Projection | All-α=1 RMSE | All-α=1 improvement over α=0.5 | Coordinate-vector RMSE | Coordinate result relative to α=1 |
|---|---:|---:|---:|---:|
| Layer 0 attention output | 0.056809 | 31.1% | 0.057253 | 0.78% worse |
| Layer 0 FFN up | 0.055200 | 49.0% | 0.055099 | 0.18% better |
| Layer 5 attention QKV | 0.046357 | 24.6% | 0.048491 | 4.60% worse |
| Layer 5 FFN up | 0.044296 | 34.2% | 0.045396 | 2.48% worse |
| Layer 11 attention QKV | 0.050756 | 34.2% | 0.052744 | 3.92% worse |
| Layer 11 FFN up | 0.048529 | 31.5% | 0.049507 | 2.02% worse |

The unweighted mean improvement of all-α=1 over α=0.5 is 34.1%, compared
with 32.5% for the coordinate-vector run. The coordinate sweep therefore does
not demonstrate a vector-alpha advantage over the correct α=1/per-channel
baseline. Its reported gain is a rediscovery of per-channel weight
quantization measured against a scalar-midpoint baseline. The 32.5% figure
must not be used as evidence for a novel vector-alpha effect.

Direct NumPy implementations of the α=1 and per-channel paths agreed to about
`6.2e-7` RMSE across these projections. They are algebraically identical;
small array-level differences arise from floating-point operation order.

This ceiling argument does not apply unchanged to the Rust calibrator's fixed
grid derived from the *unscaled* global weight maximum. That formulation can
clip scaled columns and therefore retains a genuine resolution-versus-clipping
trade-off. Any future output-weight (`w`) experiment should state its grid
policy and include α=1/direct per-channel quantization as a mandatory control.

## Experiment 04: fine grid near zero

The corrected Layer 0 FFN result contains zero channels with α=0. The existing
diagnostic therefore selected an empty cohort and terminated with
`ZeroDivisionError` when computing a percentage over zero samples. Its former
question—whether α=0 is a true optimum for 100 sampled α=0 channels—is no
longer applicable to the corrected result. The historical conclusion is
withdrawn rather than re-derived.

## Experiments not rerun

- Experiments 01 and 02 mix per-input-channel activation scaling with
  per-output-channel weight scaling. A mathematically product-preserving
  formulation must be selected before these results can be regenerated.
- Experiment 05 has its index and driver but no local TinyLlama `.npy` weight
  files. The corrected driver was not run without its declared inputs.
- Experiment 07 requires Hugging Face model assets. No corresponding local
  Hugging Face cache was present during this rerun, so the corrected protocol
  was not run.

## Reproducibility notes

- Experiment 03 was launched through a wrapper that called
  `np.random.seed(42)` before executing the committed script.
- The checked-in Experiment 03 driver otherwise generates unseeded synthetic
  activations.
- The coordinate sweep repeatedly quantizes the full weight matrix and
  recomputes the full product for each channel/candidate. The full six-layer
  run completed without numerical or shape errors but is expensive to repeat.
