import pandas as pd
import numpy as np

print("=== SUB-DATASET ANALYSIS ===")
print("Analyzing the 4 expert sub-datasets to check if they are sufficiently distinct\n")

# Analyze each sub-dataset
for i in range(1, 5):
    print(f"=== SUB{i} DATASET ===")
    df = pd.read_excel(f'data/raw/sub{i}.xlsx')
    print(f"Samples: {len(df)}")
    
    # Input analysis
    print("Input composition ranges:")
    comp_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
    for col in comp_cols:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                print(f"  {col}: {vals.min():.1f}-{vals.max():.1f} (mean={vals.mean():.1f}, std={vals.std():.2f})")
    
    # Temperature analysis
    if 'Reaction temperature (℃)' in df.columns:
        temps = df['Reaction temperature (℃)'].dropna()
        if len(temps) > 0:
            print(f"  Temperature: {temps.min():.0f}-{temps.max():.0f}°C (mean={temps.mean():.0f})")
    
    # Output analysis
    print("Output yield ranges:")
    output_cols = ['Gas', 'Liquid', 'Solid']
    for col in output_cols:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                print(f"  {col}: {vals.min():.3f}-{vals.max():.3f} (mean={vals.mean():.3f}, std={vals.std():.4f})")
    
    # Check dominant polymers
    print("Dominant polymer analysis:")
    if all(col in df.columns for col in comp_cols):
        compositions = df[comp_cols].dropna()
        if len(compositions) > 0:
            mean_comp = compositions.mean()
            dominant_polymer = mean_comp.idxmax()
            print(f"  Dominant polymer: {dominant_polymer} (mean={mean_comp[dominant_polymer]:.1f}%)")
            
            # Check for specialization
            for col in comp_cols:
                high_cases = compositions[compositions[col] > 50.0]
                if len(high_cases) > 0:
                    print(f"  High {col} cases (>50%): {len(high_cases)}/{len(compositions)} ({len(high_cases)/len(compositions)*100:.1f}%)")
    
    print()

# Cross-dataset comparison
print("=== CROSS-DATASET COMPARISON ===")
all_datasets = {}
for i in range(1, 5):
    df = pd.read_excel(f'data/raw/sub{i}.xlsx')
    all_datasets[f'sub{i}'] = df

# Compare output distributions
print("Output distribution comparison:")
output_cols = ['Gas', 'Liquid', 'Solid']
for col in output_cols:
    print(f"\n{col} yields across sub-datasets:")
    for name, df in all_datasets.items():
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                print(f"  {name}: mean={vals.mean():.3f}, std={vals.std():.4f}, range={vals.max()-vals.min():.3f}")

# Check if sub-datasets are distinct enough
print("\n=== DATASET SPECIALIZATION CHECK ===")
specializations = []
for i, (name, df) in enumerate(all_datasets.items()):
    comp_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
    if all(col in df.columns for col in comp_cols):
        compositions = df[comp_cols].dropna()
        if len(compositions) > 0:
            mean_comp = compositions.mean()
            dominant = mean_comp.idxmax()
            dominance = mean_comp[dominant]
            specializations.append((name, dominant, dominance))
            print(f"{name}: Specialized in {dominant} ({dominance:.1f}% average)")

# Check for overlap issues
print("\n=== POTENTIAL TRAINING ISSUES ===")

# 1. Check if datasets are too small
for name, df in all_datasets.items():
    if len(df) < 20:
        print(f"⚠️  {name}: Very small dataset ({len(df)} samples) - may cause overfitting")

# 2. Check if outputs have low variance
for name, df in all_datasets.items():
    for col in output_cols:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0 and vals.std() < 0.02:
                print(f"⚠️  {name}: Very low {col} variance (std={vals.std():.4f}) - experts may not learn diversity")

# 3. Check if sub-datasets are too similar
print("\nSub-dataset similarity analysis:")
if len(specializations) >= 2:
    dominant_polymers = [s[1] for s in specializations]
    unique_specializations = len(set(dominant_polymers))
    print(f"Unique polymer specializations: {unique_specializations}/4")
    if unique_specializations < 4:
        print(f"⚠️  WARNING: Some experts may be learning similar patterns!")
        print(f"Polymer specializations: {dominant_polymers}")

print("\n=== ANALYSIS COMPLETE ===") 