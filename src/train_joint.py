"""
Stage 3: Joint fine-tuning of the complete PC-MG-MoE model.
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
import matplotlib.pyplot as plt

from src.model.chem_moe import ChemMoE
from src.model.encoder import MaskedSharedEncoder
from src.model.expert import ExpertHead
from src.model.mas_gate import MASGate
from src.model.projection import ProjectionLayer
from src.data_io.dataset import load_all_datasets, ChemDataset, get_global_column_mapping, get_expert_column_indices
from src.data_io.normalizer import get_normalizer
from src.rules.hard import mass_balance_loss
from src.rules.soft import soft_penalty
from src.utils import set_seed, setup_logging, save_checkpoint, MetricsTracker, EarlyStopping, mse_no_nan


def create_combined_dataset(datasets: dict, val_split: float = 0.2, normalizer=None):
    """Create combined dataset from all sub-datasets with global output padding."""
    all_datasets = []
    
    for name, (df, input_cols, output_cols) in datasets.items():
        dataset = ChemDataset(df, input_cols, output_cols)
        
        # Pad outputs to global dimension
        global_col_mapping = get_global_column_mapping()
        global_output_dim = len(global_col_mapping)
        
        padded_y = torch.full((len(dataset), global_output_dim), float('nan'))
        
        # Fill in the columns this dataset has
        for i, col in enumerate(output_cols):
            if col in global_col_mapping:
                global_idx = global_col_mapping[col]
                padded_y[:, global_idx] = dataset.y[:, i]
        
        # Create new dataset with padded outputs
        class PaddedDataset(torch.utils.data.Dataset):
            def __init__(self, original_dataset, padded_y, normalizer=None):
                self.original = original_dataset
                self.padded_y = padded_y
                self.normalizer = normalizer
            
            def __len__(self):
                return len(self.original)
            
            def __getitem__(self, idx):
                item = self.original[idx]
                
                # Normalize inputs and outputs if normalizer is provided
                if self.normalizer is not None:
                    item["x"] = self.normalizer.normalize_inputs(item["x"].unsqueeze(0)).squeeze(0)
                    # Normalize the padded outputs (skip NaN values)
                    y_normalized = self.padded_y[idx].clone()
                    valid_mask = ~torch.isnan(y_normalized)
                    if valid_mask.any():
                        y_normalized[valid_mask] = self.normalizer.normalize_outputs(
                            y_normalized[valid_mask].unsqueeze(0)
                        ).squeeze(0)
                    item["y"] = y_normalized
                else:
                    item["y"] = self.padded_y[idx]
                
                return item
        
        padded_dataset = PaddedDataset(dataset, padded_y, normalizer)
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


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_soft: float = 0.1,
    lambda_balance: float = 0.01
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_soft = 0.0
    total_balance = 0.0
    total_mass_balance = 0.0
    n_batches = 0
    
    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["missing_mask"].to(device)
        ps_mask = batch["ps_mask"].to(device)
        
        # Forward pass
        y_pred, alpha_soft = model(x, mask, ps_mask)
        
        # Compute losses
        losses = model.compute_loss(
            y_pred, y, alpha_soft, ps_mask,
            lambda_mse=1.0,
            lambda_soft=lambda_soft,
            lambda_balance=lambda_balance
        )
        
        # Mass balance error for monitoring
        mass_balance_error = mass_balance_loss(y_pred)
        
        # Backward pass
        optimizer.zero_grad()
        losses['total'].backward()
        optimizer.step()
        
        total_loss += losses['total'].item()
        total_mse += losses['mse'].item()
        total_soft += losses['constraints'].item()
        total_balance += losses['balance'].item()
        total_mass_balance += mass_balance_error.item()
        n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "constraints": total_soft / n_batches,
        "balance": total_balance / n_batches,
        "mass_balance": total_mass_balance / n_batches
    }


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    lambda_soft: float = 0.1,
    lambda_balance: float = 0.01
) -> dict:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_soft = 0.0
    total_balance = 0.0
    total_mass_balance = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["missing_mask"].to(device)
            ps_mask = batch["ps_mask"].to(device)
            
            # Forward pass
            y_pred, alpha_soft = model(x, mask, ps_mask)
            
            # Compute losses
            losses = model.compute_loss(
                y_pred, y, alpha_soft, ps_mask,
                lambda_mse=1.0,
                lambda_soft=lambda_soft,
                lambda_balance=lambda_balance
            )
            
            # Mass balance error for monitoring
            mass_balance_error = mass_balance_loss(y_pred)
            
            total_loss += losses['total'].item()
            total_mse += losses['mse'].item()
            total_soft += losses['constraints'].item()
            total_balance += losses['balance'].item()
            total_mass_balance += mass_balance_error.item()
            n_batches += 1
    
    return {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "constraints": total_soft / n_batches,
        "balance": total_balance / n_batches,
        "mass_balance": total_mass_balance / n_batches
    }


def plot_training_curves(metrics: MetricsTracker, output_dir: Path):
    """Plot training curves for the paper."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = metrics.metrics['epoch']
    
    # MSE Loss
    axes[0, 0].plot(epochs, metrics.metrics['train_mse'], label='Train MSE', alpha=0.7)
    axes[0, 0].plot(epochs, metrics.metrics['val_mse'], label='Val MSE', alpha=0.7)
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Mass Balance Error
    axes[0, 1].plot(epochs, metrics.metrics['train_mass_balance'], label='Train', alpha=0.7)
    axes[0, 1].plot(epochs, metrics.metrics['val_mass_balance'], label='Val', alpha=0.7)
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Mass Balance Error')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Soft Penalty Loss
    axes[1, 0].plot(epochs, metrics.metrics['train_constraints'], label='Train', alpha=0.7)
    axes[1, 0].plot(epochs, metrics.metrics['val_constraints'], label='Val', alpha=0.7)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Soft Penalty Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Load Balance Loss
    axes[1, 1].plot(epochs, metrics.metrics['train_balance'], label='Train', alpha=0.7)
    axes[1, 1].plot(epochs, metrics.metrics['val_balance'], label='Val', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Load Balance Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=300, bbox_inches='tight')
    plt.close()


def analyze_routing(model: nn.Module, dataloader: DataLoader, device: torch.device, output_dir: Path):
    """Analyze and visualize routing patterns."""
    model.eval()
    all_routing = []
    all_assignments = []
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            mask = batch["missing_mask"].to(device)
            
            # Get routing weights
            _, alpha_soft = model(x, mask)
            all_routing.append(alpha_soft.cpu().numpy())
            all_assignments.append(alpha_soft.argmax(dim=1).cpu().numpy())
    
    # Combine all batches
    routing_weights = np.concatenate(all_routing, axis=0)
    assignments = np.concatenate(all_assignments, axis=0)
    
    # Plot routing heatmap
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Expert usage distribution
    expert_usage = np.bincount(assignments, minlength=4) / len(assignments)
    axes[0].bar(range(4), expert_usage)
    axes[0].set_xlabel('Expert')
    axes[0].set_ylabel('Usage Fraction')
    axes[0].set_title('Expert Usage Distribution')
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([f'Expert {i+1}' for i in range(4)])
    
    # Routing weights heatmap
    im = axes[1].imshow(routing_weights[:100].T, aspect='auto', cmap='viridis')
    axes[1].set_xlabel('Sample')
    axes[1].set_ylabel('Expert')
    axes[1].set_title('Routing Weights (First 100 Samples)')
    axes[1].set_yticks(range(4))
    axes[1].set_yticklabels([f'Expert {i+1}' for i in range(4)])
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig(output_dir / "routing_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save routing statistics
    routing_stats = {
        'expert_usage': expert_usage.tolist(),
        'routing_entropy': float(-(routing_weights * np.log(routing_weights + 1e-8)).sum(axis=1).mean()),
        'mean_routing_weights': routing_weights.mean(axis=0).tolist(),
        'std_routing_weights': routing_weights.std(axis=0).tolist()
    }
    
    import json
    with open(output_dir / "routing_stats.json", 'w') as f:
        json.dump(routing_stats, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Joint training of PC-MG-MoE")
    parser.add_argument("--encoder_path", type=str, default="models/pretrain/pretrained_encoder.pt", help="Path to pretrained encoder")
    parser.add_argument("--experts_dir", type=str, default="models/experts", help="Directory with trained experts")
    parser.add_argument("--gate_path", type=str, default="models/gate/best_gate.pt", help="Path to trained gate")
    parser.add_argument("--output_dir", type=str, default="models/joint", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=8, help="Number of encoder layers")
    parser.add_argument("--lambda_soft", type=float, default=0.1, help="Soft penalty weight")
    parser.add_argument("--lambda_balance", type=float, default=0.01, help="Load balance weight")
    parser.add_argument("--lambda_constraints", type=float, default=0.5, help="Constraint penalty weight")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(output_dir, "joint_training")
    logger.info(f"Starting joint training with args: {args}")
    
    # Load all datasets
    datasets = load_all_datasets()
    
    # Create and fit normalizer
    normalizer = get_normalizer(datasets)
    
    # Create normalized datasets
    train_dataset, val_dataset = create_combined_dataset(datasets, args.val_split, normalizer)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize complete model
    model = ChemMoE(
        input_dim=7,
        encoder_dim=args.hidden_dim,
        n_experts=4,
        use_masked_encoder=True,
        n_layers=args.n_layers
    ).to(device)
    
    # Load pretrained components
    encoder_path = Path(args.encoder_path)
    if encoder_path.exists():
        model.encoder.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        logger.info("Loaded pretrained encoder")
    
    # Load trained experts
    experts_dir = Path(args.experts_dir)
    for i in range(4):
        expert_path = experts_dir / f"expert_{i+1}" / "best_expert.pt"
        if expert_path.exists():
            model.experts[i].load_state_dict(torch.load(expert_path, map_location='cpu'))
            logger.info(f"Loaded expert {i+1}")
    
    # Load trained gate
    gate_path = Path(args.gate_path)
    if gate_path.exists():
        model.gate.load_state_dict(torch.load(gate_path, map_location='cpu'))
        logger.info("Loaded trained gate")
    
    # Optimizer for all parameters
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
    
    # Training setup
    metrics = MetricsTracker()
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-6)
    
    logger.info(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    # Training loop
    best_val_mass_balance = float('inf')
    for epoch in range(args.epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device, args.lambda_soft, args.lambda_balance)
        val_metrics = validate_epoch(model, val_loader, device, args.lambda_soft, args.lambda_balance)
        
        metrics.update(
            epoch=epoch,
            train_loss=train_metrics["loss"],
            train_mse=train_metrics["mse"],
            train_constraints=train_metrics["constraints"],
            train_balance=train_metrics["balance"],
            train_mass_balance=train_metrics["mass_balance"],
            val_loss=val_metrics["loss"],
            val_mse=val_metrics["mse"],
            val_constraints=val_metrics["constraints"],
            val_balance=val_metrics["balance"],
            val_mass_balance=val_metrics["mass_balance"]
        )
        
        logger.info(
            f"Epoch {epoch+1}/{args.epochs}: "
            f"train_loss={train_metrics['loss']:.6f}, "
            f"val_loss={val_metrics['loss']:.6f}, "
            f"val_mse={val_metrics['mse']:.6f}, "
            f"val_mass_balance={val_metrics['mass_balance']:.6f}"
        )
        
        # Update learning rate based on validation loss
        scheduler.step(val_metrics["loss"])
        
        # Save best model based on mass balance error
        if val_metrics["mass_balance"] < best_val_mass_balance:
            best_val_mass_balance = val_metrics["mass_balance"]
            model.save_pretrained(output_dir / "best_model.pt")
            # Save normalizer with the best model
            normalizer.save(output_dir / "normalizer.pkl")
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, epoch, val_metrics["loss"],
            output_dir / f"checkpoint_epoch_{epoch+1}.pt"
        )
        
        # Early stopping based on mass balance error
        if early_stopping(val_metrics["mass_balance"], model):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Save final model and generate analysis
    model.save_pretrained(output_dir / "final_model.pt")
    normalizer.save(output_dir / "normalizer.pkl")
    metrics.save(output_dir / "metrics.json")
    
    # Generate plots and analysis
    plot_training_curves(metrics, output_dir)
    analyze_routing(model, val_loader, device, output_dir)
    
    logger.info("Joint training completed!")


if __name__ == "__main__":
    main() 