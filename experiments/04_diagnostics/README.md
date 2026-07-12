# Diagnostic Experiments

> **Historical diagnostic withdrawn (2026-07-12).** Corrected Experiment 03
> produced no α=0 cohort, so the fine-grid-near-zero conclusion below is not
> applicable. See `../../results/alpha-rerun-20260711.md`.

## Overview
Fine-grained analysis of the vector alpha results.

## Experiments

### Experiment 1: Channel Position Analysis
Are non-zero α channels in special positions or random?
**Result**: Random (0.034% of channels, scattered positions)

### Experiment 2: A/B Ratio Distribution  
Do non-zero α channels have unusual A/B ratios?
**Result**: YES! All 5 non-zero channels are low A/B outliers (Z-scores: -2.16 to -4.31)

### Experiment 3: Attention vs FFN Stratification
Are non-zero α more common in certain layer types?
**Result**: NO (0.037% vs 0.033%, negligible difference)

### Experiment 5: Fine-Grained Grid Near Zero
Is α=0 a true optimum or grid artifact?
**Result**: TRUE OPTIMUM (100% stayed at α=0 with 0.01 resolution)

## Files
- `experiments_1_2_3.py` - Runs experiments 1-3
- `experiment_5_fine_grid.py` - Fine-grained grid search
- `experiment_5_fine_grid_results.csv` - Detailed results

## Conclusion
The 97% improvement is REAL, driven by correcting 99.97% of channels from α=0.5→α=0.0
