# SQ-Split vs SQ-Unified Comparison Report

**Generated**: 2026-01-17 10:18:42

## Model Comparison

| Model | Layers | A/B Mean | A/B>1 | Split MSE | Unified MSE | Split CoV | Unified CoV | Split Wins |
|-------|--------|----------|-------|-----------|-------------|-----------|-------------|------------|
| gpt2 | 12 | 0.38 | 1% | 0.0001 | 0.0001 | 80.4% | 80.4% | 65/72 |

## Optimal Alpha Values

| Model | Split α | Unified α |
|-------|---------|----------|
| gpt2 | 0.97±0.06 | 0.03±0.06 |

## Key Findings

1. **Overall Winner**: SQ-Split (65/72 vs 7/72)

2. **Average Quality Ratio**: 1.00x

3. **Average Robustness Ratio**: 1.00x (SQ-Split is more robust)

4. **A/B Ratio Pattern**: 0.6% of channels have A/B > 1.0 (consistent with α=0 optimum for SQ-Unified)

