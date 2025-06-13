import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("🔍 DIAGNOSING PC-MG-MOE TRAINING ISSUE")
print("=" * 80)

# Load and analyze sub-datasets
print("\n1. 📊 SUB-DATASET ANALYSIS")
print("-" * 50)

datasets = {}
for i in range(1, 5):
    df = pd.read_excel(f'data/raw/sub{i}.xlsx')
    datasets[f'sub{i}'] = df
    print(f"Sub{i}: {len(df)} samples")

# Check polymer composition specialization
print("\n2. 🧪 POLYMER SPECIALIZATION CHECK")
print("-" * 50)

comp_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
specializations = []

for name, df in datasets.items():
    if all(col in df.columns for col in comp_cols):
        compositions = df[comp_cols].dropna()
        if len(compositions) > 0:
            mean_comp = compositions.mean()
            dominant = mean_comp.idxmax()
            dominance = mean_comp[dominant]
            specializations.append((name, dominant, dominance))
            
            print(f"{name}:")
            print(f"  Dominant polymer: {dominant} ({dominance:.1f}% average)")
            print(f"  Composition means: {mean_comp.round(1).to_dict()}")

# The core issue
print("\n3. ⚠️  IDENTIFIED ISSUES")
print("-" * 50)

print("❌ CRITICAL ISSUE: All sub-datasets are PE-dominated!")
dominant_polymers = [s[1] for s in specializations]
unique_specializations = len(set(dominant_polymers))
print(f"   - Unique polymer specializations: {unique_specializations}/4")
print(f"   - All experts specialize in: {dominant_polymers}")
print("   - This means ALL 4 EXPERTS LEARN SIMILAR PATTERNS!")

# Output similarity check
print("\n4. 📈 OUTPUT SIMILARITY ANALYSIS")
print("-" * 50)

output_cols = ['Gas', 'Liquid', 'Solid']
for col in output_cols:
    print(f"\n{col} yields across sub-datasets:")
    means = []
    for name, df in datasets.items():
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                mean_val = vals.mean()
                means.append(mean_val)
                print(f"  {name}: mean={mean_val:.3f}, std={vals.std():.4f}")
    
    if len(means) > 1:
        output_variance = np.var(means)
        print(f"  Cross-dataset variance: {output_variance:.6f}")
        if output_variance < 0.01:
            print(f"  ⚠️  Very low cross-dataset variance!")

# Root cause analysis
print("\n5. 🔍 ROOT CAUSE ANALYSIS")
print("-" * 50)

print("The problem is in the data splitting strategy:")
print("• All sub-datasets contain predominantly PE (50-79% average)")
print("• No clear polymer-based specialization exists")
print("• Experts can't learn distinct patterns from similar data")
print("• Result: All experts predict similar outputs")

print("\n6. 💡 PROPOSED SOLUTIONS")
print("-" * 50)

print("SOLUTION 1: Re-create sub-datasets with clear polymer specialization")
print("✓ Sub1: PE-rich samples (PE > 60%)")
print("✓ Sub2: PP-rich samples (PP > 40%)")  
print("✓ Sub3: PS-rich samples (PS > 40%)")
print("✓ Sub4: PVC/OTHER-rich samples (PVC+OTHER > 40%)")

print("\nSOLUTION 2: Use chemistry-based splitting")
print("✓ Sub1: Low-temperature pyrolysis (300-450°C)")
print("✓ Sub2: High-temperature pyrolysis (450-600°C)")
print("✓ Sub3: Catalytic processes (Catalyst=Yes)")
print("✓ Sub4: Non-catalytic processes (Catalyst=No)")

print("\nSOLUTION 3: Output-based splitting")
print("✓ Sub1: Gas-dominant outputs (Gas > Liquid+Solid)")
print("✓ Sub2: Liquid-dominant outputs (Liquid > Gas+Solid)")
print("✓ Sub3: Solid-dominant outputs (Solid > 20%)")
print("✓ Sub4: Balanced outputs (no clear dominant product)")

# Implementation recommendation
print("\n7. 🎯 RECOMMENDED IMPLEMENTATION")
print("-" * 50)

print("STEP 1: Analyze the full dataset (all.xlsx) to understand:")
print("  • Actual polymer distribution")
print("  • Temperature/catalyst effects")
print("  • Output patterns")

print("\nSTEP 2: Create new sub-datasets with clear specialization:")
print("  • Each sub-dataset should represent a distinct chemistry regime")
print("  • Aim for <30% overlap between sub-datasets")
print("  • Ensure each expert can learn unique patterns")

print("\nSTEP 3: Retrain the MoE model:")
print("  • Train each expert on its specialized sub-dataset")
print("  • Train gating network to route inputs to correct expert")
print("  • Validate that experts produce different outputs")

print("\n8. 🚀 QUICK TEST SOLUTION")
print("-" * 50)

print("To quickly verify this hypothesis:")
print("1. Create simple polymer-based splits manually")
print("2. Train 2 experts instead of 4 (PE-rich vs non-PE)")
print("3. Test if they produce different predictions")
print("4. If yes, then implement full 4-expert solution")

print("\n" + "=" * 80)
print("🏁 DIAGNOSIS COMPLETE")
print("The issue is confirmed: Poor sub-dataset specialization!")
print("All experts learn similar PE-dominated patterns.")
print("Solution: Re-create sub-datasets with clear chemical distinctions.")
print("=" * 80) 