"""
Stage 0: Pretraining with masked feature reconstruction.
"""

import sys
from pathlib import Path
# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from typing import Tuple
import argparse

from src.model.encoder import MaskedSharedEncoder
from src.data_io.dataset import load_dataset
from src.utils import set_seed, setup_logging, save_checkpoint, MetricsTracker, EarlyStopping


class MaskedReconstructionModel(nn.Module):
    """Model for masked feature reconstruction pretraining."""
    
    def __init__(self, input_dim: int = 7, hidden_dim: int = 256, n_layers: int = 8):
        super().__init__()
        self.encoder = MaskedSharedEncoder(
            in_dim=input_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers
        )
        self.decoder = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass for reconstruction."""
        z = self.encoder(x, mask)
        x_recon = self.decoder(z)
        return x_recon


def create_masked_data(x: torch.Tensor, mask_prob: float = 0.15) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create masked data for pretraining.
    
    Args:
        x: (B, D) input features
        mask_prob: probability of masking each feature
        
    Returns:
        x_masked: input with some features masked (set to 0)
        mask: binary mask (1 for masked, 0 for original)
        x_original: original input for reconstruction target
    """
    batch_size, n_features = x.shape
    
    # Create random mask on the same device as input
    mask = torch.rand(batch_size, n_features, device=x.device) < mask_prob
    
    # Don't mask already missing values
    already_missing = torch.isnan(x)
    mask = mask & ~already_missing
    
    # Create masked input
    x_masked = x.clone()
    x_masked[mask] = 0.0
    
    return x_masked, mask.float(), x


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch_x in dataloader:
        batch_x = batch_x[0].to(device)  # TensorDataset returns tuple
        
        # Create masked data
        x_masked, mask, x_target = create_masked_data(batch_x)
        
        # Forward pass
        x_recon = model(x_masked, mask)
        
        # Compute loss only on masked positions
        loss = ((x_recon[mask.bool()] - x_target[mask.bool()]) ** 2).mean()
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> float:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for batch_x in dataloader:
            batch_x = batch_x[0].to(device)
            
            # Create masked data
            x_masked, mask, x_target = create_masked_data(batch_x)
            
            # Forward pass
            x_recon = model(x_masked, mask)
            
            # Compute loss only on masked positions
            loss = ((x_recon[mask.bool()] - x_target[mask.bool()]) ** 2).mean()
            
            total_loss += loss.item()
            n_batches += 1
    
    return total_loss / n_batches


def main():
    parser = argparse.ArgumentParser(description="Pretrain encoder with masked reconstruction")
    parser.add_argument("--data_path", type=str, default="data/raw/all.xlsx", help="Path to full dataset")
    parser.add_argument("--output_dir", type=str, default="models/pretrain", help="Output directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=10, help="Number of encoder layers")
    parser.add_argument("--mask_prob", type=float, default=0.15, help="Masking probability")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(output_dir, "pretrain")
    logger.info(f"Starting pretraining with args: {args}")
    
    # Load data
    df, input_cols, _ = load_dataset(Path(args.data_path))
    # Normalize input features to improve training stability
    X_df = df[input_cols]
    means = X_df.mean()
    stds = X_df.std().replace(0, 1)
    X_normed = (X_df - means) / stds
    # Save normalization parameters for downstream use
    np.save(output_dir / "pretrain_input_means.npy", means.values)
    np.save(output_dir / "pretrain_input_stds.npy", stds.values)
    X = torch.tensor(X_normed.values, dtype=torch.float32)
    
    # Train/val split
    n_samples = len(X)
    n_val = int(args.val_split * n_samples)
    indices = torch.randperm(n_samples)
    
    X_train = X[indices[n_val:]]
    X_val = X[indices[:n_val]]
    
    # Create dataloaders
    train_dataset = TensorDataset(X_train)
    val_dataset = TensorDataset(X_val)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    model = MaskedReconstructionModel(
        input_dim=len(input_cols),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Training setup
    metrics = MetricsTracker()
    early_stopping = EarlyStopping(patience=5, min_delta=1e-4)
    
    logger.info(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    # Training loop
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = validate_epoch(model, val_loader, device)
        
        metrics.update(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss
        )
        
        logger.info(f"Epoch {epoch+1}/{args.epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, epoch, val_loss,
            output_dir / f"checkpoint_epoch_{epoch+1}.pt"
        )
        
        # Early stopping
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Save final model and metrics
    torch.save(model.encoder.state_dict(), output_dir / "pretrained_encoder.pt")
    metrics.save(output_dir / "metrics.json")
    
    logger.info("Pretraining completed!")


if __name__ == "__main__":
    main() 