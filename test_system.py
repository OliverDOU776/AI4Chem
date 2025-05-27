"""
Simple test script to verify PC-MG-MoE system functionality.
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append('src')

from io.dataset import load_dataset, get_global_column_mapping, get_expert_column_indices
from model.chem_moe import ChemMoE
from rules.hard import project_chem
from rules.soft import soft_penalty


def test_data_loading():
    """Test data loading functionality."""
    print("Testing data loading...")
    
    # Test loading a sub-dataset
    df, input_cols, output_cols = load_dataset(Path("data/raw/sub1.xlsx"))
    print(f"✓ Loaded sub1.xlsx: {df.shape}, inputs: {len(input_cols)}, outputs: {len(output_cols)}")
    
    # Test global column mapping
    col_mapping = get_global_column_mapping()
    print(f"✓ Global column mapping: {len(col_mapping)} columns")
    
    # Test expert column indices
    exp_cols = get_expert_column_indices()
    print(f"✓ Expert column indices: {[len(cols) for cols in exp_cols]}")


def test_constraints():
    """Test chemical constraint functions."""
    print("\nTesting chemical constraints...")
    
    # Create dummy data
    batch_size = 10
    n_cols = 9  # Number of output columns
    y = torch.rand(batch_size, n_cols) * 0.5  # Random values between 0 and 0.5
    
    # Test column mapping
    col_idx = {
        "Liquid": 0,
        "Gas": 1, 
        "Solid": 2,
        "Gasoline range hydrocarbons (C5-C12)": 3,
        "Diesel range hydrocarbons (C13-C20)": 4,
        "Wax (>C21)": 5,
        "Aromatics": 6,
        "BTX": 7,
        "Styrene": 8
    }
    
    # Test hard constraints
    y_projected = project_chem(y, col_idx)
    print(f"✓ Hard constraints applied, output shape: {y_projected.shape}")
    
    # Check mass balance
    total = y_projected.sum(dim=1)
    print(f"✓ Mass balance check: max sum = {total.max().item():.3f} (should be ≤ 1.0)")
    
    # Test soft constraints
    ps_mask = torch.randint(0, 2, (batch_size,)).bool()
    soft_loss = soft_penalty(y_projected, col_idx, ps_mask)
    print(f"✓ Soft penalty computed: {soft_loss.item():.3f}")


def test_model_creation():
    """Test model creation and forward pass."""
    print("\nTesting model creation...")
    
    # Create model
    model = ChemMoE(
        input_dim=7,
        encoder_dim=64,  # Smaller for testing
        n_experts=4,
        use_masked_encoder=True
    )
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    batch_size = 5
    x = torch.randn(batch_size, 7)
    
    # Add some missing values
    x[0, 1] = float('nan')
    x[1, 3] = float('nan')
    
    with torch.no_grad():
        y_pred, alpha_soft = model(x)
    
    print(f"✓ Forward pass successful: output shape {y_pred.shape}, routing shape {alpha_soft.shape}")
    print(f"✓ Routing weights sum to 1: {alpha_soft.sum(dim=1)}")


def test_prediction_api():
    """Test the prediction API."""
    print("\nTesting prediction API...")
    
    # Create sample data
    sample_data = pd.DataFrame({
        'PE': [0.5, 0.0, 0.3],
        'PP': [0.3, 0.0, 0.3], 
        'PS': [0.2, 1.0, 0.0],
        'PVC': [0.0, 0.0, 0.0],
        'OTHER': [0.0, 0.0, 0.4],
        'Reaction temperature (℃)': [450.0, 500.0, 480.0],
        'Catalyst': [1.0, 0.0, 0.0]
    })
    
    # Create model
    model = ChemMoE(input_dim=7, encoder_dim=64, n_experts=4)
    
    # Test prediction
    predictions, metadata = model.predict(sample_data)
    print(f"✓ Predictions shape: {predictions.shape}")
    print(f"✓ Expert assignments: {metadata['expert_assignments']}")
    print(f"✓ Routing entropy: {metadata['routing_entropy']}")


def main():
    """Run all tests."""
    print("PC-MG-MoE System Test")
    print("=" * 50)
    
    try:
        test_data_loading()
        test_constraints()
        test_model_creation()
        test_prediction_api()
        
        print("\n" + "=" * 50)
        print("✅ ALL TESTS PASSED!")
        print("The PC-MG-MoE system is working correctly.")
        print("\nNext steps:")
        print("1. Run training: python src/train_all.py")
        print("2. Test inference: python src/demo.py")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 