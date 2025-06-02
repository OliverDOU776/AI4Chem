#!/usr/bin/env python3
"""
Test script to verify data normalization in training pipeline.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
from pathlib import Path

from data_io.dataset import load_all_datasets
from data_normalization import create_normalizer_from_datasets
from src.train_joint import create_combined_dataset

def test_normalization():
    """Test that data normalization is working correctly."""
    print("=== Testing Data Normalization in Training Pipeline ===\n")
    
    # Load datasets
    print("1. Loading datasets...")
    datasets = load_all_datasets()
    print(f"Loaded {len(datasets)} datasets")
    
    # Create normalizer and datasets
    print("\n2. Creating normalized datasets...")
    train_dataset, val_dataset, normalizer = create_combined_dataset(datasets, val_split=0.2)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    # Test data ranges
    print("\n3. Testing data ranges...")
    
    # Sample some batches
    sample_inputs = []
    sample_outputs = []
    
    for i in range(min(100, len(train_dataset))):
        sample = train_dataset[i]
        sample_inputs.append(sample['x'].numpy())
        # Only collect non-NaN outputs
        y = sample['y'].numpy()
        valid_outputs = y[~np.isnan(y)]
        if len(valid_outputs) > 0:
            sample_outputs.extend(valid_outputs)
    
    sample_inputs = np.array(sample_inputs)
    sample_outputs = np.array(sample_outputs)
    
    print(f"Input ranges:")
    print(f"  Min: {sample_inputs.min():.6f}")
    print(f"  Max: {sample_inputs.max():.6f}")
    print(f"  Mean: {sample_inputs.mean():.6f}")
    print(f"  Std: {sample_inputs.std():.6f}")
    
    print(f"\nOutput ranges:")
    print(f"  Min: {sample_outputs.min():.6f}")
    print(f"  Max: {sample_outputs.max():.6f}")
    print(f"  Mean: {sample_outputs.mean():.6f}")
    print(f"  Std: {sample_outputs.std():.6f}")
    
    # Test denormalization
    print("\n4. Testing denormalization...")
    
    # Get a sample prediction in normalized space
    sample_pred_norm = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    sample_cols = ['Gasoline', 'Diesel', 'Wax', 'BTX', 'Styrene']
    
    # Denormalize
    sample_pred_denorm = normalizer.denormalize_outputs(
        sample_pred_norm.reshape(1, -1), 
        sample_cols
    )[0]
    
    print("Sample normalized prediction:", sample_pred_norm)
    print("Sample denormalized prediction:", sample_pred_denorm)
    print("Expected range after denormalization: [0-100%]")
    
    # Check if denormalization produces reasonable ranges
    if np.all(sample_pred_denorm >= 0) and np.all(sample_pred_denorm <= 100):
        print("✅ Denormalization produces values in expected range [0-100%]")
    else:
        print("❌ Denormalization produces values outside expected range")
    
    # Test round-trip consistency
    print("\n5. Testing round-trip consistency...")
    
    # Original data point
    original_data = np.array([45.2, 23.8, 12.1, 8.9, 5.5])
    
    # Normalize then denormalize
    normalized = normalizer.normalize_outputs(original_data.reshape(1, -1), sample_cols)[0]
    recovered = normalizer.denormalize_outputs(normalized.reshape(1, -1), sample_cols)[0]
    
    print("Original:", original_data)
    print("Normalized:", normalized)
    print("Recovered:", recovered)
    print("Max difference:", np.abs(original_data - recovered).max())
    
    if np.allclose(original_data, recovered, atol=1e-3):
        print("✅ Round-trip normalization is consistent")
    else:
        print("❌ Round-trip normalization has errors")
    
    print("\n=== Normalization Test Complete ===")
    return normalizer

if __name__ == "__main__":
    test_normalization()
