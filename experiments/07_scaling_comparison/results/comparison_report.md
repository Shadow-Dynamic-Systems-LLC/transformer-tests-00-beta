# SQ-Split vs SQ-Unified Comparison Report

**Generated**: 2026-01-17 08:31:25

## Model Comparison

| Model | Layers | A/B Mean | A/B>1 | Split MSE | Unified MSE | Split CoV | Unified CoV | Split Wins |
|-------|--------|----------|-------|-----------|-------------|-----------|-------------|------------|
| tinyllama | 22 | 1.44 | 80% | 0.0000 | 0.0000 | 78.0% | 78.0% | 97/154 |

## Optimal Alpha Values

| Model | Split α | Unified α |
|-------|---------|----------|
| tinyllama | 0.93±0.07 | 0.07±0.07 |

## Key Findings

1. **Overall Winner**: SQ-Split (97/154 vs 57/154)

2. **Average Quality Ratio**: 1.00x

3. **Average Robustness Ratio**: 1.00x (SQ-Unified is more robust)

4. **A/B Ratio Pattern**: 80.1% of channels have A/B > 1.0 (consistent with α=0 optimum for SQ-Unified)

