"""
Stage 2: Train MAS-Gate with frozen encoder and experts.
"""

import sys
from pathlib import Path
# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import pandas as pd
import numpy as np
import argparse

from src.model.encoder import MaskedSharedEncoder
from src.model.expert import ExpertHead
from src.model.mas_gate import MASGate
from src.model.projection import ProjectionLayer
from src.data_io.dataset import load_all_datasets, ChemDataset, get_global_column_mapping, get_expert_column_indices
from src.utils import set_seed, setup_logging, save_checkpoint, MetricsTracker, EarlyStopping, mse_no_nan


class GateTrainingModel(nn.Module):
    """Model for training the MAS-Gate."""
    
    def __init__(
        self,
        encoder: nn.Module,
        experts: nn.ModuleList,
        gate: nn.Module,
        projector: nn.Module,
        exp_cols: list
    ):
        super().__init__()
        self.encoder = encoder
        self.experts = experts
        self.gate = gate
        self.projector = projector
        self.exp_cols = exp_cols
        self.global_output_dim = len(projector.col_idx)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple:
        """Forward pass through gate training model."""
        batch_size = x.size(0)
        
        # Encode features
        z = self.encoder(x, mask)
        
        # Route through gate
        alpha_hard, alpha_soft = self.gate(z, mask, self.training)
        
        # Get expert outputs
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            expert_pred = expert(z)
            
            # Create full output tensor
            full_output = torch.full(
                (batch_size, self.global_output_dim),
                float('nan'),
                device=x.device,
                dtype=x.dtype
            )
            full_output[:, self.exp_cols[i]] = expert_pred
            expert_outputs.append(full_output)
        
        # Aggregate expert outputs
        y_final = torch.zeros(batch_size, self.global_output_dim, device=x.device)
        for i, expert_cols in enumerate(self.exp_cols):
            expert_mask = alpha_hard[:, i] > 0
            if expert_mask.any():
                # Use proper indexing: select samples and columns separately
                y_final[expert_mask][:, expert_cols] = expert_outputs[i][expert_mask][:, expert_cols]
        
        # Apply constraints
        y_projected = self.projector(y_final)
        
        return y_projected, alpha_soft


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_entropy: float = 0.01,
    lambda_balance: float = 0.1
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_entropy = 0.0
    total_balance = 0.0
    n_batches = 0
    
    # Track expert usage for load balancing
    expert_usage = torch.zeros(model.gate.n_experts, device=device)
    
    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["missing_mask"].to(device)
        
        # Forward pass
        y_pred, alpha_soft = model(x, mask)
        
        # MSE loss (only on available targets)
        valid_mask = ~torch.isnan(y)
        if valid_mask.any():
            mse_loss = ((y_pred[valid_mask] - y[valid_mask]) ** 2).mean()
        else:
            mse_loss = torch.tensor(0.0, device=device)
        
        # Entropy loss to encourage exploration
        entropy_loss = model.gate.compute_entropy_loss(alpha_soft)
        
        # Load balancing loss to encourage equal expert usage
        expert_usage += alpha_soft.mean(dim=0)
        balance_loss = torch.var(alpha_soft.mean(dim=0)) * model.gate.n_experts
        
        # Total loss
        loss = mse_loss + lambda_entropy * entropy_loss + lambda_balance * balance_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_mse += mse_loss.item()
        total_entropy += entropy_loss.item()
        total_balance += balance_loss.item()
        n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "entropy": total_entropy / n_batches,
        "balance": total_balance / n_batches,
        "expert_usage": (expert_usage / n_batches).detach().cpu().numpy().tolist()
    }


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    lambda_entropy: float = 0.01,
    lambda_balance: float = 0.1
) -> dict:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_entropy = 0.0
    total_balance = 0.0
    n_batches = 0
    
    expert_usage = torch.zeros(model.gate.n_experts, device=device)
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["missing_mask"].to(device)
            
            # Forward pass
            y_pred, alpha_soft = model(x, mask)
            
            # MSE loss (only on available targets)
            valid_mask = ~torch.isnan(y)
            if valid_mask.any():
                mse_loss = ((y_pred[valid_mask] - y[valid_mask]) ** 2).mean()
            else:
                mse_loss = torch.tensor(0.0, device=device)
            
            # Entropy loss
            entropy_loss = model.gate.compute_entropy_loss(alpha_soft)
            
            # Load balancing loss
            expert_usage += alpha_soft.mean(dim=0)
            balance_loss = torch.var(alpha_soft.mean(dim=0)) * model.gate.n_experts
            
            # Total loss
            loss = mse_loss + lambda_entropy * entropy_loss + lambda_balance * balance_loss
            
            total_loss += loss.item()
            total_mse += mse_loss.item()
            total_entropy += entropy_loss.item()
            total_balance += balance_loss.item()
            n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "entropy": total_entropy / n_batches,
        "balance": total_balance / n_batches,
        "expert_usage": (expert_usage / n_batches).detach().cpu().numpy().tolist()
    }


def create_combined_dataset(datasets: dict, val_split: float = 0.2):
    """Create combined dataset from all sub-datasets."""
    all_datasets = []
    
    for name, (df, input_cols, output_cols) in datasets.items():
        # Create dataset for this sub-dataset
        dataset = ChemDataset(df, input_cols, output_cols)
        
        # Pad outputs to global dimension
        global_col_mapping = get_global_column_mapping()
        global_output_dim = len(global_col_mapping)
        
        # Create new dataset with padded outputs
        padded_y = torch.full((len(dataset), global_output_dim), float('nan'))
        
        # Fill in the columns this dataset has
        for i, col in enumerate(output_cols):
            if col in global_col_mapping:
                global_idx = global_col_mapping[col]
                padded_y[:, global_idx] = dataset.y[:, i]
        
        # Create new dataset with padded outputs
        class PaddedDataset(torch.utils.data.Dataset):
            def __init__(self, original_dataset, padded_y):
                self.original = original_dataset
                self.padded_y = padded_y
            
            def __len__(self):
                return len(self.original)
            
            def __getitem__(self, idx):
                item = self.original[idx]
                item["y"] = self.padded_y[idx]
                return item
        
        padded_dataset = PaddedDataset(dataset, padded_y)
        all_datasets.append(padded_dataset)
    
    # Combine all datasets
    combined_dataset = ConcatDataset(all_datasets)
    
    # Train/val split
    n_samples = len(combined_dataset)
    n_val = int(val_split * n_samples)
    indices = torch.randperm(n_samples)
    
    train_indices = indices[n_val:]
    val_indices = indices[:n_val]
    
    train_dataset = torch.utils.data.Subset(combined_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(combined_dataset, val_indices)
    
    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description="Train MAS-Gate")
    parser.add_argument("--encoder_path", type=str, default="models/pretrain/pretrained_encoder.pt", help="Path to pretrained encoder")
    parser.add_argument("--experts_dir", type=str, default="models/experts", help="Directory with trained experts")
    parser.add_argument("--output_dir", type=str, default="models/gate", help="Output directory")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=10, help="Number of encoder layers")
    parser.add_argument("--lambda_entropy", type=float, default=0.01, help="Entropy loss weight")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(output_dir, "gate_training")
    logger.info(f"Starting gate training with args: {args}")
    
    # Load all datasets
    datasets = load_all_datasets()
    train_dataset, val_dataset = create_combined_dataset(datasets, args.val_split)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model components
    encoder = MaskedSharedEncoder(
        in_dim=7,  # Fixed input dimension
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers
    )
    
    # Load pretrained encoder
    encoder_path = Path(args.encoder_path)
    if encoder_path.exists():
        encoder.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        logger.info("Loaded pretrained encoder")
    else:
        logger.warning("No pretrained encoder found")
    
    # Freeze encoder
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Load trained experts
    experts = nn.ModuleList()
    experts_dir = Path(args.experts_dir)
    exp_cols = get_expert_column_indices()
    
    for i in range(4):
        expert_path = experts_dir / f"expert_{i+1}" / "best_expert.pt"
        expert_head = ExpertHead(args.hidden_dim, len(exp_cols[i]))
        
        if expert_path.exists():
            expert_head.load_state_dict(torch.load(expert_path, map_location='cpu'))
            logger.info(f"Loaded expert {i+1}")
        else:
            logger.warning(f"Expert {i+1} not found, using random initialization")
        
        # Freeze expert
        for param in expert_head.parameters():
            param.requires_grad = False
        
        experts.append(expert_head)
    
    # Initialize MAS-Gate
    gate = MASGate(
        encoder_dim=args.hidden_dim,
        input_dim=7,
        n_experts=4
    )
    
    # Initialize projection layer
    col_idx = get_global_column_mapping()
    projector = ProjectionLayer(col_idx)
    
    # Create training model
    model = GateTrainingModel(encoder, experts, gate, projector, exp_cols).to(device)
    
    # Optimizer (only gate parameters)
    optimizer = optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Training setup
    metrics = MetricsTracker()
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-5)
    
    logger.info(f"Gate has {sum(p.numel() for p in gate.parameters())} trainable parameters")
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device, args.lambda_entropy, 0.1)
        val_metrics = validate_epoch(model, val_loader, device, args.lambda_entropy, 0.1)
        
        metrics.update(
            epoch=epoch,
            train_loss=train_metrics["loss"],
            train_mse=train_metrics["mse"],
            train_entropy=train_metrics["entropy"],
            train_balance=train_metrics["balance"],
            val_loss=val_metrics["loss"],
            val_mse=val_metrics["mse"],
            val_entropy=val_metrics["entropy"],
            val_balance=val_metrics["balance"]
        )
        
        logger.info(
            f"Epoch {epoch+1}/{args.epochs}: "
            f"train_loss={train_metrics['loss']:.6f}, "
            f"val_loss={val_metrics['loss']:.6f}, "
            f"val_mse={val_metrics['mse']:.6f}, "
            f"train_balance={train_metrics['balance']:.6f}, "
            f"expert_usage={train_metrics['expert_usage']}"
        )
        
        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(gate.state_dict(), output_dir / "best_gate.pt")
        
        # Save checkpoint
        save_checkpoint(
            gate, optimizer, epoch, val_metrics["loss"],
            output_dir / f"checkpoint_epoch_{epoch+1}.pt"
        )
        
        # Early stopping
        if early_stopping(val_metrics["loss"], gate):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Save final model and metrics
    torch.save(gate.state_dict(), output_dir / "final_gate.pt")
    metrics.save(output_dir / "metrics.json")
    
    logger.info("Gate training completed!")


if __name__ == "__main__":
    main() 