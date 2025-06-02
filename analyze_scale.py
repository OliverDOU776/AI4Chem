import pandas as pd
import numpy as np

# Load the data
df = pd.read_excel('data/raw/all.xlsx', engine='openpyxl')

# Define input and output columns
input_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER', 'Reaction temperature (℃)', 'Catalyst']
output_cols = ['Liquid', 'Gas', 'Solid', 'Gasoline range hydrocarbons (C5-C12)', 
               'Diesel range hydrocarbons (C13-C20)', 'Wax (>C21)', 'Aromatics', 'BTX', 'Styrene']

print("OUTPUT COLUMN ANALYSIS:")
print("="*60)
for col in output_cols:
    values = df[col].dropna()
    if len(values) > 0:
        print(f"\n{col}:")
        print(f"  Count: {len(values)}")
        print(f"  Range: [{values.min():.3f}, {values.max():.3f}]")
        print(f"  Mean: {values.mean():.3f}")
        print(f"  Std: {values.std():.3f}")
        print(f"  Scale type: {'Percentage (0-100)' if values.max() > 10 else 'Fraction (0-1)'}")

print("\n\nINPUT COLUMN ANALYSIS:")
print("="*60)
for col in input_cols:
    if col != 'Catalyst':  # Skip categorical
        values = df[col].dropna()
        print(f"\n{col}:")
        print(f"  Range: [{values.min():.3f}, {values.max():.3f}]")
        print(f"  Mean: {values.mean():.3f}")
        print(f"  Std: {values.std():.3f}")

print("\n\nSCALE MISMATCH ANALYSIS:")
print("="*60)
print("The data has severe scale mismatches:")
print("- Polymer compositions (PE, PP, PS, PVC, OTHER): 0-100%")
print("- Temperature: 500-800°C")
print("- Product yields: Mix of 0-1 fractions and 0-100 percentages")
print("This explains the high MSE loss (~2100) - we're predicting values on different scales!")
