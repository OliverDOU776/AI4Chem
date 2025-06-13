import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=== DATASET ANALYSIS ===")

# Load the full dataset
df = pd.read_excel('data/raw/all.xlsx')
print(f"Total samples: {len(df)}")
print(f"Columns: {list(df.columns)}")

# Input columns analysis
print("\n=== INPUT DISTRIBUTION ===")
input_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER', 'Reaction temperature (℃)', 'Catalyst']
for col in input_cols:
    if col in df.columns:
        values = df[col].dropna()
        print(f"{col}: min={values.min():.3f}, max={values.max():.3f}, mean={values.mean():.3f}, std={values.std():.3f}")
        print(f"  Missing values: {df[col].isna().sum()}/{len(df)} ({df[col].isna().sum()/len(df)*100:.1f}%)")

# Output columns analysis  
print("\n=== OUTPUT DISTRIBUTION ===")
output_cols = ['Gas', 'Liquid', 'Solid']
for col in output_cols:
    if col in df.columns:
        values = df[col].dropna()
        print(f"{col}: min={values.min():.3f}, max={values.max():.3f}, mean={values.mean():.3f}, std={values.std():.3f}")
        print(f"  Missing values: {df[col].isna().sum()}/{len(df)} ({df[col].isna().sum()/len(df)*100:.1f}%)")

# Check data diversity
print("\n=== DATA DIVERSITY ANALYSIS ===")

# Check if inputs are diverse enough
print("Input composition diversity:")
comp_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
if all(col in df.columns for col in comp_cols):
    compositions = df[comp_cols].dropna()
    print(f"  Total composition vectors: {len(compositions)}")
    
    # Check for pure polymer cases
    for i, col in enumerate(comp_cols):
        pure_cases = compositions[compositions[col] > 0.9]
        print(f"  Pure {col} cases (>90%): {len(pure_cases)}")
    
    # Check composition sums
    comp_sums = compositions.sum(axis=1)
    print(f"  Composition sums: min={comp_sums.min():.3f}, max={comp_sums.max():.3f}")
    print(f"  Perfect sums (=1.0): {(abs(comp_sums - 1.0) < 0.01).sum()}/{len(comp_sums)}")

# Temperature diversity
if 'Reaction temperature (℃)' in df.columns:
    temps = df['Reaction temperature (℃)'].dropna()
    print(f"Temperature range: {temps.min():.0f}-{temps.max():.0f}°C")
    print(f"Unique temperatures: {temps.nunique()}")

# Catalyst diversity
if 'Catalyst' in df.columns:
    catalysts = df['Catalyst'].dropna()
    print(f"Catalyst values: {sorted(catalysts.unique())}")

# Check output diversity
print("\n=== OUTPUT DIVERSITY ===")
if all(col in df.columns for col in output_cols):
    outputs = df[output_cols].dropna()
    print(f"Output vectors: {len(outputs)}")
    
    # Check if outputs are too similar
    for col in output_cols:
        values = outputs[col]
        unique_values = values.nunique()
        print(f"{col}: {unique_values} unique values (range: {values.std():.4f} std)")
        
        # Show some sample values
        sample_values = sorted(values.unique())[:10]
        print(f"  Sample values: {[f'{v:.3f}' for v in sample_values]}")

# Check for potential overfitting indicators
print("\n=== POTENTIAL ISSUES ===")

# 1. Too few samples
if len(df) < 100:
    print("⚠️  WARNING: Very small dataset (<100 samples)")

# 2. Too many missing values
missing_ratio = df.isna().sum().sum() / (len(df) * len(df.columns))
if missing_ratio > 0.3:
    print(f"⚠️  WARNING: High missing data ratio ({missing_ratio:.1%})")

# 3. Low output variance
if all(col in df.columns for col in output_cols):
    for col in output_cols:
        values = df[col].dropna()
        if values.std() < 0.05:
            print(f"⚠️  WARNING: Very low variance in {col} (std={values.std():.4f})")

print("\n=== ANALYSIS COMPLETE ===") 