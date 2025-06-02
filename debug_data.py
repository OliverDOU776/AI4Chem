#!/usr/bin/env python3
"""
Debug script to examine data and identify model learning issues.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
import pandas as pd
import numpy as np
from data_io.dataset import load_dataset, load_all_datasets, get_global_column_mapping

def examine_data():
    """Examine the actual data to understand target ranges and patterns."""
    print("="*60)
    print("EXAMINING PC-MG-MoE DATA")
    print("="*60)
    
    # Load all datasets
    print("\n1. Loading all sub-datasets...")
    datasets = load_all_datasets()
    
    all_targets = []
    
    for name, (df, input_cols, output_cols) in datasets.items():
        print(f"\n--- {name} ---")
        print(f"Shape: {df.shape}")
        print(f"Input columns: {input_cols}")
        print(f"Output columns: {output_cols}")
        
        # Check input ranges
        print(f"\nInput ranges:")
        for col in input_cols:
            if col in df.columns:
                values = df[col].dropna()
                print(f"  {col}: {values.min():.4f} to {values.max():.4f}")
        
        # Check output ranges
        print(f"\nOutput ranges:")
        for col in output_cols:
            if col in df.columns:
                values = df[col].dropna()
                if len(values) > 0:
                    print(f"  {col}: {values.min():.4f} to {values.max():.4f} (mean: {values.mean():.4f})")
                    all_targets.extend(values.tolist())
                else:
                    print(f"  {col}: NO DATA")
    
    # Overall target statistics
    if all_targets:
        all_targets = np.array(all_targets)
        print(f"\n2. OVERALL TARGET STATISTICS:")
        print(f"   Range: {all_targets.min():.4f} to {all_targets.max():.4f}")
        print(f"   Mean: {all_targets.mean():.4f}")
        print(f"   Std: {all_targets.std():.4f}")
        print(f"   Total samples: {len(all_targets)}")
    
    return datasets

def examine_model_outputs():
    """Load trained model and examine its outputs."""
    print("\n3. EXAMINING MODEL OUTPUTS...")
    
    try:
        from model.chem_moe import ChemMoE
        from rules.soft_constraints import soft_project_chem
        
        # Load model
        model_path = Path("models/joint/best_model.pt")
        if model_path.exists():
            model = ChemMoE.from_pretrained(model_path)
            model.eval()
            
            # Create simple test input
            test_input = torch.tensor([[0.5, 0.3, 0.2, 0.0, 0.0, 450.0, 1.0]], dtype=torch.float32)
            
            with torch.no_grad():
                # Get raw expert outputs before projection
                z = model.encoder(test_input, torch.zeros_like(test_input))
                
                print(f"Encoded features shape: {z.shape}")
                print(f"Encoded features range: {z.min():.4f} to {z.max():.4f}")
                
                # Check individual expert outputs
                for i, expert in enumerate(model.experts):
                    expert_out = expert(z)
                    print(f"Expert {i+1} raw output: {expert_out.flatten()}")
                
                # Check gate output
                alpha_hard, alpha_soft = model.gate(z, torch.zeros_like(test_input), training=False)
                print(f"Gate hard: {alpha_hard.flatten()}")
                print(f"Gate soft: {alpha_soft.flatten()}")
                
                # Full forward pass
                y_pred, alpha_soft = model(test_input)
                print(f"Final prediction: {y_pred.flatten()}")
        else:
            print("No trained model found at models/joint/best_model.pt")
            
    except Exception as e:
        print(f"Error examining model: {e}")

def check_loss_computation():
    """Check if loss computation is working correctly."""
    print("\n4. EXAMINING LOSS COMPUTATION...")
    
    # Create dummy data
    batch_size = 4
    global_output_dim = 9  # From get_global_column_mapping
    
    # Realistic target values (between 0 and 1)
    y_true = torch.rand(batch_size, global_output_dim) * 0.8  # 0 to 0.8
    y_pred = torch.rand(batch_size, global_output_dim) * 0.8  # 0 to 0.8
    alpha_soft = torch.softmax(torch.randn(batch_size, 4), dim=1)
    
    print(f"y_true range: {y_true.min():.4f} to {y_true.max():.4f}")
    print(f"y_pred range: {y_pred.min():.4f} to {y_pred.max():.4f}")
    
    # Compute MSE manually
    mse = ((y_pred - y_true) ** 2).mean()
    print(f"MSE with realistic values: {mse:.6f}")
    
    # Now try with extreme values
    y_pred_extreme = torch.ones_like(y_true) * 100  # Very large predictions
    mse_extreme = ((y_pred_extreme - y_true) ** 2).mean()
    print(f"MSE with extreme predictions (100): {mse_extreme:.6f}")

if __name__ == "__main__":
    datasets = examine_data()
    examine_model_outputs()
    check_loss_computation()
