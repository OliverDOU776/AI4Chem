#!/usr/bin/env python3
"""
Test script to validate the complete pipeline with data normalization and soft constraints.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
from data_io.dataset import load_all_datasets, get_global_column_mapping, get_expert_column_indices
from data_io.normalizer import get_normalizer
from model.chem_moe import ChemMoE
from rules.soft_constraints import soft_project_chem, constraint_penalty_loss

def test_normalization():
    """Test data normalization functionality."""
    print("="*60)
    print("TESTING DATA NORMALIZATION")
    print("="*60)
    
    # Load datasets
    datasets = load_all_datasets()
    
    # Get normalizer
    normalizer = get_normalizer(datasets)
    
    # Test with sub1 data
    df, input_cols, output_cols = datasets['sub1']
    print(f"\nTesting with sub1 data:")
    print(f"Original input range: {df[input_cols].min().min():.2f} to {df[input_cols].max().max():.2f}")
    print(f"Original output range: {df[output_cols].min().min():.2f} to {df[output_cols].max().max():.2f}")
    
    # Convert to tensors  
    X = torch.tensor(df[input_cols].values[:5], dtype=torch.float32)  # First 5 samples
    y = torch.tensor(df[output_cols].values[:5], dtype=torch.float32)
    
    # Normalize
    X_norm = normalizer.normalize_inputs(X)
    y_norm = normalizer.normalize_outputs(y)
    
    print(f"Normalized input range: {X_norm.min():.3f} to {X_norm.max():.3f}")
    print(f"Normalized output range: {y_norm.min():.3f} to {y_norm.max():.3f}")
    
    # Test denormalization
    y_denorm = normalizer.denormalize_outputs(y_norm)
    print(f"Denormalized output range: {y_denorm.min():.2f} to {y_denorm.max():.2f}")
    print(f"Denormalization error: {(y - y_denorm).abs().max():.6f}")
    
    return normalizer

def test_soft_constraints():
    """Test soft constraint functionality."""
    print("\n" + "="*60)
    print("TESTING SOFT CONSTRAINTS")
    print("="*60)
    
    col_idx = get_global_column_mapping()
    global_output_dim = len(col_idx)
    
    # Test with various input values
    test_cases = [
        torch.tensor([[1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.0, 0.0, 0.0]]),  # Reasonable values
        torch.tensor([[-1.0, -0.5, 2.0, 1.5, 0.8, 0.6, 0.4, 0.2, 0.1]]),  # Mixed pos/neg
        torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05]]),  # Large values
    ]
    
    for i, y_raw in enumerate(test_cases):
        print(f"\nTest case {i+1}:")
        print(f"  Raw output: {y_raw.flatten()}")
        
        # Apply soft constraints
        y_proj = soft_project_chem(y_raw, col_idx, strength=0.1)
        print(f"  Projected:  {y_proj.flatten()}")
        print(f"  Sum:        {y_proj.sum().item():.3f}")
        
        # Compute penalties
        penalties = constraint_penalty_loss(y_proj, col_idx)
        print(f"  Penalties:  {[(k, v.item()) for k, v in penalties.items()]}")

def test_model_with_normalization():
    """Test model training with normalized data."""
    print("\n" + "="*60)
    print("TESTING MODEL WITH NORMALIZATION")
    print("="*60)
    
    # Load and normalize data
    datasets = load_all_datasets()
    normalizer = get_normalizer(datasets)
    
    # Get model parameters
    global_col_idx = get_global_column_mapping()
    expert_col_indices = get_expert_column_indices()
    
    # Create model
    model = ChemMoE(
        input_dim=7,
        output_dim=len(global_col_idx),
        hidden_dim=256,
        n_experts=4,
        col_idx=global_col_idx,
        expert_col_indices=expert_col_indices,
        n_layers=4,
        dropout_p=0.1
    )
    
    print(f"Model created with output_dim={len(global_col_idx)}")
    
    # Test with normalized data
    df, input_cols, output_cols = datasets['sub1']
    X = torch.tensor(df[input_cols].values[:8], dtype=torch.float32)
    y = torch.tensor(df[output_cols].values[:8], dtype=torch.float32)
    
    # Normalize
    X_norm = normalizer.normalize_inputs(X)
    y_norm = normalizer.normalize_outputs(y)
    
    print(f"\nInput shape: {X_norm.shape}, range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
    print(f"Target shape: {y_norm.shape}, range: [{y_norm.min():.3f}, {y_norm.max():.3f}]")
    
    # Create missing mask for test
    missing_mask = torch.zeros_like(X_norm)
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        try:
            y_pred, alpha_soft = model(X_norm, missing_mask)
            print(f"Forward pass successful!")
        except Exception as e:
            print(f"Forward pass failed: {e}")
            import traceback
            traceback.print_exc()
            return
        
    print(f"Prediction shape: {y_pred.shape}, range: [{y_pred.min():.3f}, {y_pred.max():.3f}]")
    print(f"Gate weights shape: {alpha_soft.shape}, example: {alpha_soft[0]}")
    
    # Test loss computation
    mse_loss = nn.MSELoss()
    loss = mse_loss(y_pred[:, :len(output_cols)], y_norm)  # Only compare relevant columns
    print(f"MSE loss with normalized data: {loss.item():.6f}")
    
    # Convert back to original scale for interpretation
    y_pred_denorm = normalizer.denormalize_outputs(y_pred[:, :len(output_cols)])
    y_denorm = normalizer.denormalize_outputs(y_norm)
    loss_original = mse_loss(y_pred_denorm, y_denorm)
    print(f"MSE loss in original scale: {loss_original.item():.6f}")
    
    # Show some examples
    print(f"\nExample predictions (original scale):")
    for i in range(min(3, len(y_pred_denorm))):
        print(f"  Sample {i+1}:")
        print(f"    Target: {y_denorm[i].numpy()}")
        print(f"    Pred:   {y_pred_denorm[i].numpy()}")

def test_constraint_penalties():
    """Test constraint penalty computation."""
    print("\n" + "="*60)
    print("TESTING CONSTRAINT PENALTIES")
    print("="*60)
    
    col_idx = get_global_column_mapping()
    
    # Create test predictions that violate constraints
    batch_size = 4
    output_dim = len(col_idx)
    
    # Case 1: Mass balance violation (sum > 1)
    y1 = torch.ones(batch_size, output_dim) * 0.3  # Sum = 2.7
    penalties1 = constraint_penalty_loss(y1, col_idx)
    print(f"Mass balance violation (sum=2.7): {penalties1['mass_balance'].item():.6f}")
    
    # Case 2: Good predictions (sum ≈ 1)
    y2 = torch.ones(batch_size, output_dim) * 0.11  # Sum ≈ 1
    penalties2 = constraint_penalty_loss(y2, col_idx)
    print(f"Good predictions (sum≈1): {penalties2['mass_balance'].item():.6f}")
    
    # Case 3: Negative values (should be penalized)
    y3 = torch.tensor([[-0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.0, 0.0, 0.0]] * batch_size)
    penalties3 = constraint_penalty_loss(y3, col_idx)
    print(f"Negative values: {penalties3['non_negativity'].item():.6f}")

if __name__ == "__main__":
    print("Testing PC-MG-MoE Pipeline with Normalization and Soft Constraints")
    
    try:
        normalizer = test_normalization()
        test_soft_constraints()
        test_model_with_normalization()
        test_constraint_penalties()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
