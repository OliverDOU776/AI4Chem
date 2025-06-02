#!/usr/bin/env python3
"""
Complete training pipeline with data normalization and improved soft constraints.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json

from data_io.dataset import load_all_datasets, get_global_column_mapping, get_expert_column_indices
from data_io.normalizer import get_normalizer
from model.chem_moe import ChemMoE
from rules.soft_constraints import constraint_penalty_loss

def create_normalized_dataset(datasets, normalizer, batch_size=32):
    """Create normalized datasets for training."""
    train_loaders = {}
    
    for name, (df, input_cols, output_cols) in datasets.items():
        # Convert to tensors
        X = torch.tensor(df[input_cols].values, dtype=torch.float32)
        y = torch.tensor(df[output_cols].values, dtype=torch.float32)
        
        # Normalize
        X_norm = normalizer.normalize_inputs(X)
        y_norm = normalizer.normalize_outputs(y)
        
        # Create dataset
        from torch.utils.data import Dataset
        class NormalizedDataset(Dataset):
            def __init__(self, X_norm, y_norm, X_orig):
                self.X_norm = X_norm
                self.y_norm = y_norm
                self.X_orig = X_orig
                
            def __len__(self):
                return len(self.X_norm)
                
            def __getitem__(self, idx):
                return {
                    "x": self.X_norm[idx],
                    "y": self.y_norm[idx],
                    "missing_mask": torch.isnan(self.X_orig[idx]).float(),
                    "ps_mask": self.X_orig[idx, 2] > 0  # PS column
                }
        
        dataset = NormalizedDataset(X_norm, y_norm, X)
        train_loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return train_loaders

def train_normalized_model():
    """Train the complete model with normalized data."""
    print("="*60)
    print("TRAINING PC-MG-MoE WITH NORMALIZATION")
    print("="*60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load and normalize data
    datasets = load_all_datasets()
    normalizer = get_normalizer(datasets)
    
    # Get model parameters
    global_col_idx = get_global_column_mapping()
    expert_col_indices = get_expert_column_indices()
    
    print(f"Global columns: {list(global_col_idx.keys())}")
    print(f"Expert column indices: {expert_col_indices}")
    
    # Create model
    model = ChemMoE(
        input_dim=7,
        output_dim=len(global_col_idx),
        hidden_dim=512,  # Optimized
        n_experts=4,
        col_idx=global_col_idx,
        expert_col_indices=expert_col_indices,
        n_layers=8,  # Optimized
        dropout_p=0.1
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create normalized dataloaders
    train_loaders = create_normalized_dataset(datasets, normalizer, batch_size=64)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    mse_loss = nn.MSELoss()
    
    # Training
    num_epochs = 20
    model.train()
    
    all_losses = []
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        # Combine data from all sub-datasets
        all_batches = []
        for name, loader in train_loaders.items():
            for batch in loader:
                all_batches.append((name, batch))
        
        np.random.shuffle(all_batches)  # Shuffle across datasets
        
        pbar = tqdm(all_batches, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for dataset_name, batch in pbar:
            optimizer.zero_grad()
            
            x = batch["x"].to(device)
            y_true = batch["y"].to(device)
            ps_mask = batch["ps_mask"].to(device)
            
            # Get relevant output columns for this dataset
            _, _, output_cols = datasets[dataset_name]
            output_indices = [global_col_idx[col] for col in output_cols]
            
            # Forward pass
            y_pred, alpha_soft = model(x)
            
            # Extract relevant predictions
            y_pred_relevant = y_pred[:, output_indices]
            
            # Main loss (MSE on normalized data)
            mse = mse_loss(y_pred_relevant, y_true)
            
            # Constraint penalties (on full output)
            penalties = constraint_penalty_loss(y_pred, global_col_idx)
            constraint_loss = sum(penalties.values())
            
            # Total loss
            total_loss = mse + 0.1 * constraint_loss
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            epoch_losses.append(total_loss.item())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{total_loss.item():.4f}",
                'MSE': f"{mse.item():.4f}",
                'Constraint': f"{constraint_loss.item():.4f}"
            })
        
        avg_loss = np.mean(epoch_losses)
        all_losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")
        
        # Validation on a few samples
        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                # Test with sub1 data
                df, input_cols, output_cols = datasets['sub1']
                X_test = torch.tensor(df[input_cols].values[:5], dtype=torch.float32)
                y_test = torch.tensor(df[output_cols].values[:5], dtype=torch.float32)
                
                X_test_norm = normalizer.normalize_inputs(X_test).to(device)
                y_test_norm = normalizer.normalize_outputs(y_test)
                
                y_pred_test, _ = model(X_test_norm)
                y_pred_test = y_pred_test[:, :len(output_cols)]  # Relevant columns
                
                # Convert back to original scale
                y_pred_orig = normalizer.denormalize_outputs(y_pred_test.cpu())
                
                print(f"\nValidation examples (original scale):")
                for i in range(2):
                    print(f"  Sample {i+1}:")
                    print(f"    True: {y_test[i].numpy()}")
                    print(f"    Pred: {y_pred_orig[i].numpy()}")
                    
            model.train()
    
    # Save final model
    save_dir = Path("models/normalized")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'input_dim': 7,
            'output_dim': len(global_col_idx),
            'hidden_dim': 512,
            'n_experts': 4,
            'n_layers': 8,
            'dropout_p': 0.1,
            'global_col_idx': global_col_idx,
            'expert_col_indices': expert_col_indices,
        },
        'training_losses': all_losses,
        'normalizer_stats': {
            'input_stats': normalizer.input_stats,
            'output_stats': normalizer.output_stats,
        }
    }, save_dir / "final_model.pt")
    
    print(f"\nModel saved to {save_dir / 'final_model.pt'}")
    print(f"Final loss: {all_losses[-1]:.4f}")
    
    return model, normalizer, all_losses

def test_model_predictions(model, normalizer, datasets):
    """Test model predictions on all datasets."""
    print("\n" + "="*60)
    print("TESTING MODEL PREDICTIONS")
    print("="*60)
    
    model.eval()
    device = next(model.parameters()).device
    global_col_idx = get_global_column_mapping()
    
    with torch.no_grad():
        for name, (df, input_cols, output_cols) in datasets.items():
            print(f"\n--- {name} ---")
            
            # Test on first 3 samples
            X_test = torch.tensor(df[input_cols].values[:3], dtype=torch.float32)
            y_test = torch.tensor(df[output_cols].values[:3], dtype=torch.float32)
            
            # Normalize inputs
            X_test_norm = normalizer.normalize_inputs(X_test).to(device)
            
            # Predict
            y_pred, alpha_soft = model(X_test_norm)
            
            # Get relevant output columns
            output_indices = [global_col_idx[col] for col in output_cols]
            y_pred_relevant = y_pred[:, output_indices]
            
            # Denormalize predictions
            y_pred_orig = normalizer.denormalize_outputs(y_pred_relevant.cpu())
            
            # Show results
            for i in range(3):
                print(f"  Sample {i+1}:")
                print(f"    True: {y_test[i].numpy()}")
                print(f"    Pred: {y_pred_orig[i].numpy()}")
                print(f"    Gate: {alpha_soft[i].cpu().numpy()}")

if __name__ == "__main__":
    # Train model
    model, normalizer, losses = train_normalized_model()
    
    # Test predictions
    datasets = load_all_datasets()
    test_model_predictions(model, normalizer, datasets)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
