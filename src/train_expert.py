"""
Stage 1: Train individual experts on sub-datasets.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

from model.encoder import MaskedSharedEncoder
from model.expert import ExpertHead
from model.projection import ProjectionLayer
from io.dataset import load_dataset, ChemDataset, get_global_column_mapping, get_expert_column_indices
from rules.hard import mass_balance_loss, constraint_violation_loss
from utils import set_seed, setup_logging, save_checkpoint, MetricsTracker, EarlyStopping, mse_no_nan


class ExpertModel(nn.Module):
    """Single expert model with encoder and projection."""
    
    def __init__(
        self,
        encoder: nn.Module,
        expert_head: nn.Module,
        projector: nn.Module,
        expert_cols: list
    ):
        super().__init__()
        self.encoder = encoder
        self.expert_head = expert_head
        self.projector = projector
        self.expert_cols = expert_cols
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass through expert model."""
        # Encode features
        z = self.encoder(x, mask)
        
        # Expert prediction
        expert_pred = self.expert_head(z)
        
        # Create full output tensor
        batch_size = x.size(0)
        full_output = torch.zeros(batch_size, len(self.projector.col_idx), device=x.device)
        full_output[:, self.expert_cols] = expert_pred
        
        # Apply constraints
        projected = self.projector(full_output)
        
        # Return only expert columns
        return projected[:, self.expert_cols]


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_h: float = 100.0
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_constraint = 0.0
    n_batches = 0
    
    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["missing_mask"].to(device)
        
        # Forward pass
        y_pred = model(x, mask)
        
        # MSE loss
        mse_loss = mse_no_nan(y_pred, y)
        
        # Constraint violation loss
        constraint_loss = constraint_violation_loss(y_pred, model.projector.col_idx)
        
        # Total loss
        loss = mse_loss + lambda_h * constraint_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_mse += mse_loss.item()
        total_constraint += constraint_loss.item()
        n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "constraint": total_constraint / n_batches
    }


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    lambda_h: float = 100.0
) -> dict:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_constraint = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["missing_mask"].to(device)
            
            # Forward pass
            y_pred = model(x, mask)
            
            # MSE loss
            mse_loss = mse_no_nan(y_pred, y)
            
            # Constraint violation loss
            constraint_loss = constraint_violation_loss(y_pred, model.projector.col_idx)
            
            # Total loss
            loss = mse_loss + lambda_h * constraint_loss
            
            total_loss += loss.item()
            total_mse += mse_loss.item()
            total_constraint += constraint_loss.item()
            n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "constraint": total_constraint / n_batches
    }


def train_expert(
    expert_idx: int,
    encoder_path: Path,
    output_dir: Path,
    args
) -> None:
    """Train a single expert."""
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expert_dir = output_dir / f"expert_{expert_idx + 1}"
    expert_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(expert_dir, f"expert_{expert_idx + 1}")
    logger.info(f"Training expert {expert_idx + 1}")
    
    # Load data
    sub_path = Path(f"data/raw/sub{expert_idx + 1}.xlsx")
    df, input_cols, output_cols = load_dataset(sub_path)
    
    # Create dataset
    dataset = ChemDataset(df, input_cols, output_cols)
    
    # Train/val split
    n_samples = len(dataset)
    n_val = int(args.val_split * n_samples)
    indices = torch.randperm(n_samples)
    
    train_indices = indices[n_val:]
    val_indices = indices[:n_val]
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model components
    encoder = MaskedSharedEncoder(
        in_dim=len(input_cols),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers
    )
    
    # Load pretrained encoder
    if encoder_path.exists():
        encoder.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        logger.info("Loaded pretrained encoder")
    else:
        logger.warning("No pretrained encoder found, using random initialization")
    
    # Freeze encoder
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Create expert head
    expert_head = ExpertHead(args.hidden_dim, len(output_cols))
    
    # Create projection layer
    col_idx = get_global_column_mapping()
    projector = ProjectionLayer(col_idx)
    
    # Get expert column indices
    exp_cols = get_expert_column_indices()[expert_idx]
    
    # Create model
    model = ExpertModel(encoder, expert_head, projector, exp_cols).to(device)
    
    # Optimizer (only expert head parameters)
    optimizer = optim.AdamW(expert_head.parameters(), lr=args.lr)
    
    # Training setup
    metrics = MetricsTracker()
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-5)
    
    logger.info(f"Expert {expert_idx + 1} has {sum(p.numel() for p in expert_head.parameters())} trainable parameters")
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device, args.lambda_h)
        val_metrics = validate_epoch(model, val_loader, device, args.lambda_h)
        
        metrics.update(
            epoch=epoch,
            train_loss=train_metrics["loss"],
            train_mse=train_metrics["mse"],
            train_constraint=train_metrics["constraint"],
            val_loss=val_metrics["loss"],
            val_mse=val_metrics["mse"],
            val_constraint=val_metrics["constraint"]
        )
        
        logger.info(
            f"Epoch {epoch+1}/{args.epochs}: "
            f"train_loss={train_metrics['loss']:.6f}, "
            f"val_loss={val_metrics['loss']:.6f}, "
            f"val_mse={val_metrics['mse']:.6f}"
        )
        
        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(expert_head.state_dict(), expert_dir / "best_expert.pt")
        
        # Save checkpoint
        save_checkpoint(
            expert_head, optimizer, epoch, val_metrics["loss"],
            expert_dir / f"checkpoint_epoch_{epoch+1}.pt"
        )
        
        # Early stopping
        if early_stopping(val_metrics["loss"], expert_head):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Save final model and metrics
    torch.save(expert_head.state_dict(), expert_dir / "final_expert.pt")
    metrics.save(expert_dir / "metrics.json")
    
    logger.info(f"Expert {expert_idx + 1} training completed!")


def main():
    parser = argparse.ArgumentParser(description="Train individual experts")
    parser.add_argument("--encoder_path", type=str, default="models/pretrain/pretrained_encoder.pt", help="Path to pretrained encoder")
    parser.add_argument("--output_dir", type=str, default="models/experts", help="Output directory")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=8, help="Number of encoder layers")
    parser.add_argument("--lambda_h", type=float, default=100.0, help="Constraint loss weight")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = Path(args.encoder_path)
    
    # Train all four experts
    for expert_idx in range(4):
        train_expert(expert_idx, encoder_path, output_dir, args)


if __name__ == "__main__":
    main() 