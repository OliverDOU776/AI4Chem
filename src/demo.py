"""
Demo script for PC-MG-MoE model inference.
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

from model.chem_moe import ChemMoE
from data_io.dataset import load_dataset


def create_sample_data():
    """Create sample input data for demonstration."""
    # Sample polymer compositions and conditions
    samples = [
        # [PE, PP, PS, PVC, OTHER, Temp, Catalyst]
        [0.5, 0.3, 0.2, 0.0, 0.0, 450.0, 1.0],  # PE/PP/PS blend
        [0.0, 0.0, 1.0, 0.0, 0.0, 500.0, 0.0],  # Pure PS
        [0.0, 0.0, 0.0, 1.0, 0.0, 400.0, 1.0],  # Pure PVC
        [0.3, 0.3, 0.0, 0.0, 0.4, 480.0, 0.0],  # PE/PP/OTHER blend
    ]
    
    columns = ['PE', 'PP', 'PS', 'PVC', 'OTHER', 'Reaction temperature (℃)', 'Catalyst']
    df = pd.DataFrame(samples, columns=columns)
    
    return df


def main():
    parser = argparse.ArgumentParser(description="Demo PC-MG-MoE model")
    parser.add_argument("--model_path", type=str, default="models/joint/best_model.pt", help="Path to trained model")
    parser.add_argument("--input_file", type=str, default=None, help="Input CSV file (optional)")
    parser.add_argument("--output_file", type=str, default="predictions.csv", help="Output CSV file")
    
    args = parser.parse_args()
    
    # Load model
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Download the public checkpoint bundle and extract it into models/ before running the demo.")
        return
    
    print("Loading PC-MG-MoE model...")
    model = ChemMoE.from_pretrained(model_path)
    model.eval()
    
    # Load input data
    if args.input_file:
        df = pd.read_csv(args.input_file)
        print(f"Loaded {len(df)} samples from {args.input_file}")
    else:
        df = create_sample_data()
        print("Using sample data:")
        print(df)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions, metadata = model.predict(df)
    
    # Display results
    print("\nPredictions:")
    print(predictions)
    
    print("\nRouting information:")
    expert_assignments = metadata['expert_assignments']
    routing_weights = metadata['routing_weights']
    
    for i, (assignment, weights) in enumerate(zip(expert_assignments, routing_weights)):
        print(f"Sample {i+1}: Expert {assignment+1} (weights: {weights})")
    
    # Save results
    output_df = pd.concat([df, predictions], axis=1)
    output_df.to_csv(args.output_file, index=False)
    print(f"\nResults saved to {args.output_file}")
    
    # Display some analysis
    print("\nModel Analysis:")
    print(f"Expert usage: {np.bincount(expert_assignments, minlength=4) / len(expert_assignments)}")
    print(f"Average routing entropy: {metadata['routing_entropy'].mean():.3f}")
    
    # Check mass balance
    total_yields = predictions.sum(axis=1)
    print(f"Mass balance (should be ≤ 1.0): {total_yields.values}")
    
    print("\nDemo completed!")


if __name__ == "__main__":
    main() 