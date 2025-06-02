#!/usr/bin/env python3
"""
Test the soft constraint projection to see what's happening.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
from rules.soft_constraints import soft_project_chem
from data_io.dataset import get_global_column_mapping

def test_constraint_projection():
    print("="*60)
    print("TESTING SOFT CONSTRAINT PROJECTION")
    print("="*60)
    
    col_idx = get_global_column_mapping()
    print(f"Column mapping: {col_idx}")
    
    # Test input from the model
    test_input = torch.tensor([[2.0320, -0.1893, -0.0768, 0.7758, -0.0471, -0.1722, -0.1437, -0.0754, -0.1035]])
    print(f"Raw input: {test_input.flatten()}")
    
    # Apply constraint with different strengths
    for strength in [0.0, 0.01, 0.1, 0.5]:
        projected = soft_project_chem(test_input, col_idx, strength=strength)
        print(f"Strength {strength}: {projected.flatten()}")
        print(f"  Sum: {projected.sum().item():.4f}")
        print(f"  Min: {projected.min().item():.4f}")
        print(f"  Max: {projected.max().item():.4f}")

if __name__ == "__main__":
    test_constraint_projection()
