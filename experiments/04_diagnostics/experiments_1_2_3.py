#!/usr/bin/env python3
"""
Quick Experiments 1-3 on GPT-2 Vector Alpha Data
"""

import pandas as pd
import numpy as np
from collections import defaultdict

print("=" * 70)
print("EXPERIMENT 1: CHANNEL POSITION ANALYSIS")
print("=" * 70)
print("Question: Are non-zero α channels in special positions or scattered?\n")

# Load all per-channel results
layers = [
    ("gpt2_layer0_c_proj", "Layer 0 Attn Out", 768),
    ("gpt2_layer0_c_fc", "Layer 0 FFN Up", 3072),
    ("gpt2_layer5_c_attn", "Layer 5 Attn QKV", 2304),
    ("gpt2_layer5_c_fc", "Layer 5 FFN Up", 3072),
    ("gpt2_layer11_c_attn", "Layer 11 Attn QKV", 2304),
    ("gpt2_layer11_c_fc", "Layer 11 FFN Up", 3072),
]

all_nonzero = {}
for file_prefix, layer_name, n_channels in layers:
    df = pd.read_csv(f"{file_prefix}_vector_alpha.csv")

    nonzero_channels = df[df['optimal_alpha'] > 0]['channel'].values
    nonzero_alphas = df[df['optimal_alpha'] > 0]['optimal_alpha'].values

    all_nonzero[layer_name] = {
        'channels': nonzero_channels,
        'alphas': nonzero_alphas,
        'total': n_channels
    }

    print(f"{layer_name} ({n_channels} channels):")
    if len(nonzero_channels) > 0:
        print(f"  Non-zero α count: {len(nonzero_channels)}")
        print(f"  Positions: {list(nonzero_channels)}")
        print(f"  α values: {list(nonzero_alphas)}")

        # Check for patterns
        if len(nonzero_channels) > 1:
            spacing = np.diff(sorted(nonzero_channels))
            print(f"  Spacing between positions: {list(spacing)}")

        # Check if clustered at start/end
        early = sum(c < n_channels * 0.1 for c in nonzero_channels)
        late = sum(c > n_channels * 0.9 for c in nonzero_channels)
        print(f"  In first 10%: {early}, In last 10%: {late}")
    else:
        print(f"  All α = 0 (pure zero)")
    print()

# Summary
total_channels = sum(info['total'] for info in all_nonzero.values())
total_nonzero = sum(len(info['channels']) for info in all_nonzero.values())
print(f"SUMMARY: {total_nonzero} non-zero out of {total_channels} total channels ({100*total_nonzero/total_channels:.3f}%)")

print("\n" + "=" * 70)
print("EXPERIMENT 2: A/B RATIO DISTRIBUTION")
print("=" * 70)
print("Question: Do non-zero α channels have unusual A/B ratios?\n")

for file_prefix, layer_name, n_channels in layers:
    df = pd.read_csv(f"{file_prefix}_vector_alpha.csv")

    zero_channels = df[df['optimal_alpha'] == 0]
    nonzero_channels = df[df['optimal_alpha'] > 0]

    print(f"{layer_name}:")
    print(f"  α=0 channels (n={len(zero_channels)}):")
    print(f"    A/B ratio: mean={zero_channels['ab_ratio'].mean():.2f}, "
          f"median={zero_channels['ab_ratio'].median():.2f}, "
          f"std={zero_channels['ab_ratio'].std():.2f}")
    print(f"    Range: [{zero_channels['ab_ratio'].min():.2f}, {zero_channels['ab_ratio'].max():.2f}]")

    if len(nonzero_channels) > 0:
        print(f"  α>0 channels (n={len(nonzero_channels)}):")
        print(f"    A/B ratio: mean={nonzero_channels['ab_ratio'].mean():.2f}, "
              f"median={nonzero_channels['ab_ratio'].median():.2f}, "
              f"std={nonzero_channels['ab_ratio'].std():.2f}")
        print(f"    Range: [{nonzero_channels['ab_ratio'].min():.2f}, {nonzero_channels['ab_ratio'].max():.2f}]")

        # Are they outliers?
        z_scores = []
        for idx, row in nonzero_channels.iterrows():
            z = (row['ab_ratio'] - zero_channels['ab_ratio'].mean()) / zero_channels['ab_ratio'].std()
            z_scores.append(z)
        print(f"    Z-scores relative to α=0 distribution: {[f'{z:.2f}' for z in z_scores]}")

        # Check if they're in the tails
        p10, p90 = zero_channels['ab_ratio'].quantile([0.1, 0.9])
        in_tails = sum((r < p10 or r > p90) for r in nonzero_channels['ab_ratio'])
        print(f"    In tails (< p10 or > p90): {in_tails}/{len(nonzero_channels)}")
    else:
        print(f"  α>0 channels: None")
    print()

print("\n" + "=" * 70)
print("EXPERIMENT 3: ATTENTION VS FFN STRATIFICATION")
print("=" * 70)
print("Question: Are non-zero α more common in attention or FFN layers?\n")

attn_stats = {'total': 0, 'nonzero': 0, 'layers': []}
ffn_stats = {'total': 0, 'nonzero': 0, 'layers': []}

for file_prefix, layer_name, n_channels in layers:
    df = pd.read_csv(f"{file_prefix}_vector_alpha.csv")
    nonzero_count = (df['optimal_alpha'] > 0).sum()

    if 'Attn' in layer_name or 'QKV' in layer_name:
        attn_stats['total'] += n_channels
        attn_stats['nonzero'] += nonzero_count
        attn_stats['layers'].append((layer_name, nonzero_count, n_channels))
    else:  # FFN
        ffn_stats['total'] += n_channels
        ffn_stats['nonzero'] += nonzero_count
        ffn_stats['layers'].append((layer_name, nonzero_count, n_channels))

print("ATTENTION LAYERS:")
for layer_name, nonzero, total in attn_stats['layers']:
    print(f"  {layer_name}: {nonzero}/{total} non-zero ({100*nonzero/total:.3f}%)")
print(f"  TOTAL: {attn_stats['nonzero']}/{attn_stats['total']} "
      f"({100*attn_stats['nonzero']/attn_stats['total']:.3f}%)")

print("\nFFN LAYERS:")
for layer_name, nonzero, total in ffn_stats['layers']:
    print(f"  {layer_name}: {nonzero}/{total} non-zero ({100*nonzero/total:.3f}%)")
print(f"  TOTAL: {ffn_stats['nonzero']}/{ffn_stats['total']} "
      f"({100*ffn_stats['nonzero']/ffn_stats['total']:.3f}%)")

print("\nCOMPARISON:")
attn_ratio = attn_stats['nonzero'] / attn_stats['total'] if attn_stats['total'] > 0 else 0
ffn_ratio = ffn_stats['nonzero'] / ffn_stats['total'] if ffn_stats['total'] > 0 else 0
print(f"  Attention: {100*attn_ratio:.3f}% channels with α>0")
print(f"  FFN:       {100*ffn_ratio:.3f}% channels with α>0")

if attn_ratio > ffn_ratio:
    print(f"  → Attention layers have {attn_ratio/ffn_ratio if ffn_ratio > 0 else float('inf'):.2f}× higher rate")
elif ffn_ratio > attn_ratio:
    print(f"  → FFN layers have {ffn_ratio/attn_ratio if attn_ratio > 0 else float('inf'):.2f}× higher rate")
else:
    print(f"  → No difference")

print("\n" + "=" * 70)
print("SYNTHESIS")
print("=" * 70)
print(f"Overall: {total_nonzero}/{total_channels} channels have α>0 ({100*total_nonzero/total_channels:.3f}%)")
print(f"This is {'SPARSE' if total_nonzero < total_channels * 0.01 else 'COMMON'} "
      f"({'<1%' if total_nonzero < total_channels * 0.01 else '>1%'})")

if total_nonzero > 0:
    print("\nKey observations:")
    print("1. Position pattern: Check if channels cluster or scatter above")
    print("2. A/B ratio pattern: Check if non-zero channels are outliers")
    print("3. Layer type pattern: Check attention vs FFN difference")
else:
    print("\nNOTE: All channels optimized to α=0!")
    print("This suggests:")
    print("  - GPT-2 has uniformly high A/B ratios (activations >> weights)")
    print("  - The α=0 rule applies universally for this model")
    print("  - Grid resolution (0.1 steps) may be too coarse for fine distinctions")
