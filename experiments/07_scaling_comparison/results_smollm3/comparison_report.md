# SQ-Split vs SQ-Unified Comparison Report

**Generated**: 2026-01-17 10:59:31

## Model Comparison

| Model | Layers | A/B Mean | A/B>1 | Split MSE | Unified MSE | Split CoV | Unified CoV | Split Wins |
|-------|--------|----------|-------|-----------|-------------|-----------|-------------|------------|
| smollm3 | 36 | 1.49 | 87% | 0.0000 | 0.0000 | 74.6% | 74.6% | 146/252 |

## Optimal Alpha Values

| Model | Split α | Unified α |
|-------|---------|----------|
| smollm3 | 0.91±0.10 | 0.09±0.10 |

## Key Findings

1. **Overall Winner**: SQ-Split (146/252 vs 106/252)

2. **Average Quality Ratio**: 1.00x

3. **Average Robustness Ratio**: 1.00x (SQ-Unified is more robust)

4. **A/B Ratio Pattern**: 87.3% of channels have A/B > 1.0 (consistent with α=0 optimum for SQ-Unified)

