import pandas as pd
import numpy as np
from pathlib import Path

print("🔄 CREATING BETTER SUB-DATASETS FOR MoE")
print("=" * 60)

# Load the full dataset
df = pd.read_excel('data/raw/all.xlsx')
print(f"Original dataset: {len(df)} samples")

# Check composition columns
comp_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
print(f"Composition columns: {comp_cols}")

# Analyze polymer distribution in full dataset
print("\n📊 FULL DATASET ANALYSIS")
print("-" * 40)
compositions = df[comp_cols].dropna()
for col in comp_cols:
    values = compositions[col]
    high_cases = len(values[values > 50])
    print(f"{col}: {high_cases} cases >50% ({high_cases/len(values)*100:.1f}%)")

# Strategy 1: Polymer-based splitting
print("\n🧪 STRATEGY 1: POLYMER-BASED SPLITTING")
print("-" * 40)

# Create masks for different polymer specializations
pe_mask = df['PE'] > 60  # PE-dominant
pp_mask = (df['PP'] > 30) & (df['PE'] < 60)  # PP-significant 
ps_mask = (df['PS'] > 20) & (df['PE'] < 70)  # PS-significant
other_mask = (df['PVC'] + df['OTHER'] > 20) & (df['PE'] < 60)  # PVC/OTHER-significant

print(f"PE-dominant (PE>60%): {pe_mask.sum()} samples")
print(f"PP-significant (PP>30% & PE<60%): {pp_mask.sum()} samples") 
print(f"PS-significant (PS>20% & PE<70%): {ps_mask.sum()} samples")
print(f"PVC/OTHER-significant (PVC+OTHER>20% & PE<60%): {other_mask.sum()} samples")

# Check for sufficient samples
min_samples = 50
viable_splits = []
if pe_mask.sum() >= min_samples:
    viable_splits.append(('PE-dominant', pe_mask))
if pp_mask.sum() >= min_samples:
    viable_splits.append(('PP-significant', pp_mask))
if ps_mask.sum() >= min_samples:
    viable_splits.append(('PS-significant', ps_mask))
if other_mask.sum() >= min_samples:
    viable_splits.append(('PVC/OTHER-significant', other_mask))

print(f"\nViable polymer-based splits: {len(viable_splits)}")

# Strategy 2: Temperature + Catalyst based splitting
print("\n🌡️ STRATEGY 2: TEMPERATURE + CATALYST SPLITTING")
print("-" * 40)

if 'Reaction temperature (℃)' in df.columns and 'Catalyst' in df.columns:
    temp_col = 'Reaction temperature (℃)'
    temp_median = df[temp_col].median()
    
    # Create 4 distinct regimes
    low_temp_no_cat = (df[temp_col] < temp_median) & (df['Catalyst'] == 0)
    low_temp_cat = (df[temp_col] < temp_median) & (df['Catalyst'] == 1) 
    high_temp_no_cat = (df[temp_col] >= temp_median) & (df['Catalyst'] == 0)
    high_temp_cat = (df[temp_col] >= temp_median) & (df['Catalyst'] == 1)
    
    print(f"Low temp + No catalyst: {low_temp_no_cat.sum()} samples")
    print(f"Low temp + Catalyst: {low_temp_cat.sum()} samples")
    print(f"High temp + No catalyst: {high_temp_no_cat.sum()} samples") 
    print(f"High temp + Catalyst: {high_temp_cat.sum()} samples")
    
    temp_splits = [
        ('Low-temp-no-cat', low_temp_no_cat),
        ('Low-temp-cat', low_temp_cat),
        ('High-temp-no-cat', high_temp_no_cat),
        ('High-temp-cat', high_temp_cat)
    ]
    
    # Filter for sufficient samples
    temp_viable = [(name, mask) for name, mask in temp_splits if mask.sum() >= min_samples]
    print(f"Viable temperature-based splits: {len(temp_viable)}")

# Strategy 3: Output-based splitting
print("\n📈 STRATEGY 3: OUTPUT-BASED SPLITTING")
print("-" * 40)

output_cols = ['Gas', 'Liquid', 'Solid']
if all(col in df.columns for col in output_cols):
    outputs = df[output_cols].dropna()
    
    # Define output-based regimes
    gas_dominant = outputs['Gas'] > (outputs['Liquid'] + outputs['Solid'])
    liquid_dominant = outputs['Liquid'] > (outputs['Gas'] + outputs['Solid'])
    solid_dominant = outputs['Solid'] > 20  # High solid yield
    balanced = ~(gas_dominant | liquid_dominant | solid_dominant)
    
    print(f"Gas-dominant: {gas_dominant.sum()} samples")
    print(f"Liquid-dominant: {liquid_dominant.sum()} samples")
    print(f"Solid-dominant: {solid_dominant.sum()} samples") 
    print(f"Balanced: {balanced.sum()} samples")
    
    output_splits = [
        ('Gas-dominant', gas_dominant),
        ('Liquid-dominant', liquid_dominant),
        ('Solid-dominant', solid_dominant),
        ('Balanced', balanced)
    ]
    
    output_viable = [(name, mask) for name, mask in output_splits if mask.sum() >= min_samples]
    print(f"Viable output-based splits: {len(output_viable)}")

# Choose best strategy
print("\n🎯 RECOMMENDED STRATEGY")
print("-" * 40)

if len(temp_viable) >= 4:
    chosen_strategy = temp_viable[:4]
    strategy_name = "Temperature + Catalyst"
elif len(output_viable) >= 4:
    chosen_strategy = output_viable[:4] 
    strategy_name = "Output-based"
elif len(viable_splits) >= 2:
    # Combine strategies to get 4 splits
    chosen_strategy = viable_splits[:2]
    if len(temp_viable) >= 2:
        chosen_strategy.extend(temp_viable[:2])
    strategy_name = "Combined Polymer + Temperature"
else:
    print("❌ Not enough distinct data for proper MoE splitting!")
    print("Consider using fewer experts (2-3) or collecting more diverse data.")
    chosen_strategy = []
    strategy_name = "None"

if chosen_strategy:
    print(f"Using: {strategy_name}")
    print("Creating new sub-datasets...")
    
    # Create output directory
    output_dir = Path("data/raw/better_splits")
    output_dir.mkdir(exist_ok=True)
    
    # Save new sub-datasets
    for i, (name, mask) in enumerate(chosen_strategy, 1):
        subset = df[mask].copy()
        output_path = output_dir / f"sub{i}.xlsx"
        subset.to_excel(output_path, index=False)
        print(f"  Sub{i} ({name}): {len(subset)} samples -> {output_path}")
        
        # Show composition summary
        if all(col in subset.columns for col in comp_cols):
            comp_means = subset[comp_cols].mean()
            dominant = comp_means.idxmax()
            print(f"    Dominant: {dominant} ({comp_means[dominant]:.1f}%)")
    
    print(f"\n✅ Created {len(chosen_strategy)} specialized sub-datasets!")
    print("Next steps:")
    print("1. Copy these to data/raw/ (replacing old sub1-4.xlsx)")
    print("2. Retrain experts: python src/train_expert.py")
    print("3. Retrain gating: python src/train_gate.py") 
    print("4. Train joint model: python src/train_joint.py")
    
else:
    print("\n💡 ALTERNATIVE SOLUTIONS:")
    print("1. Use 2-expert MoE (PE-rich vs mixed)")
    print("2. Collect more diverse polymer compositions")
    print("3. Use a single model instead of MoE")

print("\n" + "=" * 60) 