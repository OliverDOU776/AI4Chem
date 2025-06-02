#!/usr/bin/env python3
"""
Quick test to check if the model produces non-zero outputs.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
from data_io.dataset import load_all_datasets, get_global_column_mapping, get_expert_column_indices
from data_io.normalizer import get_normalizer
from model.chem_moe import ChemMoE

def test_model_outputs():
    """Test model to ensure it produces non-zero outputs."""
    print("Testing model outputs with minimal constraints...")
    
    # Load data and normalizer
    datasets = load_all_datasets()
    normalizer = get_normalizer(datasets)
    
    # Get model parameters
    global_col_idx = get_global_column_mapping()
    expert_col_indices = get_expert_column_indices()
    
    # Create a small model for testing
    model = ChemMoE(
        input_dim=7,
        output_dim=len(global_col_idx),
        hidden_dim=64,  # Small for quick testing
        n_experts=4,
        col_idx=global_col_idx,
        expert_col_indices=expert_col_indices,
        n_layers=2,
        dropout_p=0.0  # No dropout for testing
    )
    
    print(f"Created model with output_dim={len(global_col_idx)}")
    
    # Create test input
    df, input_cols, output_cols = datasets['sub1']
    X = torch.tensor(df[input_cols].values[:4], dtype=torch.float32)  # 4 samples
    X_norm = normalizer.normalize_inputs(X)
    
    print(f"Input shape: {X_norm.shape}")
    print(f"Input range: [{X_norm.min():.3f}, {X_norm.max():.3f}]")
    
    # Test model in training mode (allows gradients)
    model.train()
    y_pred, alpha_soft = model(X_norm)
    
    print(f"Output shape: {y_pred.shape}")
    print(f"Output range: [{y_pred.min():.6f}, {y_pred.max():.6f}]")
    print(f"Output mean: {y_pred.mean():.6f}")
    print(f"Gate weights: {alpha_soft[0]}")
    
    # Check individual expert outputs before aggregation
    print("\nIndividual expert outputs:")
    with torch.no_grad():
        z = model.encoder(X_norm, torch.zeros_like(X_norm))
        for i, expert in enumerate(model.experts):
            expert_out = expert(z)
            print(f"Expert {i+1}: range [{expert_out.min():.3f}, {expert_out.max():.3f}], mean {expert_out.mean():.3f}")
    
    # Test if model has any non-zero gradients
    if y_pred.requires_grad:
        loss = y_pred.sum()
        loss.backward()
        
        # Check if any parameters have gradients
        total_grad_norm = 0
        for name, param in model.named_parameters():
            if param.grad is not None:
                total_grad_norm += param.grad.norm().item()
        
        print(f"Total gradient norm: {total_grad_norm:.6f}")
        
        if total_grad_norm > 0:
            print("✓ Model has non-zero gradients - learning should work")
        else:
            print("✗ No gradients - model may have issues")
    
    # Check for any zero-output issues
    if y_pred.max().item() == 0:
        print("✗ All outputs are zero - constraint projection too aggressive")
    else:
        print("✓ Model produces non-zero outputs")

if __name__ == "__main__":
    test_model_outputs()
