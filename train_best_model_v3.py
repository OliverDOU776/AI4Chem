#!/usr/bin/env python3
"""
Train the best PC-MG-MoE model v3 - Ensemble approach with data augmentation.

Key improvements:
1. Ensemble of 5 models with different seeds
2. Data augmentation (noise injection, feature dropout)
3. Mixup training
4. Better architecture tuning
5. Focus on sub1 first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
from sklearn.model_selection import KFold

from data_io.dataset import load_all_datasets
from data_io.normalizer import DataNormalizer


class ResidualBlock(nn.Module):
    def __init__(self, dim, expansion=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.ff(self.norm(x))


class DeepMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=384, n_blocks=6, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, expansion=4, dropout=dropout)
            for _ in range(n_blocks)
        ])

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        # Initialize
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.output_head(h)


class AugmentedDataset(Dataset):
    def __init__(self, X, y, augment=True, noise_std=0.02, feature_dropout=0.1):
        self.X = X
        self.y = y
        self.augment = augment
        self.noise_std = noise_std
        self.feature_dropout = feature_dropout

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx].clone()

        if self.augment and self.training:
            # Add noise
            x = x + torch.randn_like(x) * self.noise_std

            # Feature dropout
            if torch.rand(1).item() < 0.3:
                mask = torch.rand(x.shape) > self.feature_dropout
                x = x * mask.float()

        return x, y

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    mixed_y = lam * y + (1 - lam) * y[index]

    return mixed_x, mixed_y


def train_single_model(X_train, y_train, X_val, y_val, device, config, seed=42):
    """Train a single model and return training history."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create datasets
    train_dataset = AugmentedDataset(X_train, y_train, augment=True)
    val_dataset = AugmentedDataset(X_val, y_val, augment=False)
    train_dataset.train()
    val_dataset.eval()

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

    # Create model
    model = DeepMLP(
        input_dim=X_train.shape[1],
        output_dim=y_train.shape[1],
        hidden_dim=config['hidden_dim'],
        n_blocks=config['n_blocks'],
        dropout=config['dropout']
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['lr'],
        epochs=config['epochs'],
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy='cos'
    )

    best_val_loss = float('inf')
    best_state = None
    no_improve = 0

    # Track training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'best_epoch': 0
    }

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_dataset.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # Mixup
            if config.get('mixup', False) and np.random.rand() < 0.5:
                X_batch, y_batch = mixup_data(X_batch, y_batch, alpha=0.2)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = nn.functional.mse_loss(y_pred, y_batch)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_dataset.eval()
        val_loss = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                y_pred = model(X_batch)
                val_loss += nn.functional.mse_loss(y_pred, y_batch).item()

        val_loss /= len(val_loader)

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            history['best_epoch'] = epoch
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= config['patience']:
            break

    model.load_state_dict(best_state)
    return model, best_val_loss, history


def train_ensemble_kfold(X, y, device, config, n_folds=5, n_seeds=3):
    """Train ensemble with K-Fold cross-validation."""
    models = []
    fold_metrics = []
    all_histories = []

    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\n  Fold {fold+1}/{n_folds}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train multiple seeds per fold
        for seed_idx in range(n_seeds):
            seed = 42 + fold * 100 + seed_idx

            model, val_loss, history = train_single_model(
                X_train, y_train, X_val, y_val,
                device, config, seed=seed
            )
            models.append(model)
            all_histories.append({
                'fold': fold,
                'seed': seed_idx,
                'history': history
            })

            print(f"    Seed {seed_idx+1}: Val Loss = {val_loss:.6f}")

        # Evaluate fold
        model.eval()
        with torch.no_grad():
            y_pred = model(X_val.to(device)).cpu()
            fold_mse = nn.functional.mse_loss(y_pred, y_val).item()
            fold_metrics.append(fold_mse)

    print(f"\n  Cross-validation MSE: {np.mean(fold_metrics):.6f} (+/- {np.std(fold_metrics):.6f})")

    return models, all_histories


def predict_ensemble(models, X, device):
    """Make predictions using ensemble."""
    predictions = []

    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(X.to(device)).cpu()
            predictions.append(pred)

    # Average predictions
    return torch.stack(predictions).mean(dim=0)


def main():
    print("="*70)
    print("TRAINING PC-MG-MoE ENSEMBLE MODEL V3")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    datasets = load_all_datasets()

    # Create normalizer
    normalizer = DataNormalizer()
    normalizer.fit(datasets)

    # Configuration
    config = {
        'hidden_dim': 384,
        'n_blocks': 6,
        'dropout': 0.1,
        'lr': 3e-4,
        'weight_decay': 1e-4,
        'batch_size': 32,
        'epochs': 200,
        'patience': 30,
        'mixup': True
    }

    all_models = {}
    all_metrics = {}
    all_histories = {}

    for name, (df, input_cols, output_cols) in datasets.items():
        print(f"\n{'='*70}")
        print(f"Training ensemble for {name} ({len(df)} samples)")
        print(f"  Outputs: {output_cols}")
        print("="*70)

        # Prepare data
        X = torch.tensor(df[input_cols].values, dtype=torch.float32)
        y = torch.tensor(df[output_cols].values, dtype=torch.float32)

        # Normalize
        X_norm = normalizer.normalize_inputs(X)
        y_norm = normalizer.normalize_outputs(y)

        # Train ensemble
        models, histories = train_ensemble_kfold(
            X_norm, y_norm, device, config,
            n_folds=5, n_seeds=2
        )

        all_models[name] = models
        all_histories[name] = histories

        # Evaluate ensemble
        y_pred_norm = predict_ensemble(models, X_norm, device)
        y_pred = normalizer.denormalize_outputs(y_pred_norm).numpy()
        y_true = y.numpy()

        # Overall metrics
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # Per-output metrics
        per_output = {}
        for i, col in enumerate(output_cols):
            y_t = y_true[:, i]
            y_p = y_pred[:, i]
            pearson, _ = pearsonr(y_t, y_p)
            per_output[col] = {
                'mse': float(mean_squared_error(y_t, y_p)),
                'mae': float(mean_absolute_error(y_t, y_p)),
                'rmse': float(np.sqrt(mean_squared_error(y_t, y_p))),
                'r2': float(r2_score(y_t, y_p)),
                'pearson_r': float(pearson)
            }

        all_metrics[name] = {
            'overall': {'mse': float(mse), 'mae': float(mae), 'r2': float(r2)},
            'per_output': per_output
        }

        print(f"\n  Ensemble Results for {name}:")
        print(f"    Overall: MSE={mse:.2f}, MAE={mae:.2f}, R²={r2:.3f}")
        for col, m in per_output.items():
            print(f"    {col}: RMSE={m['rmse']:.2f}, R²={m['r2']:.3f}, Pearson r={m['pearson_r']:.3f}")

    # Save models
    save_dir = Path("models/best_ensemble")
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, models in all_models.items():
        for i, model in enumerate(models):
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config
            }, save_dir / f"model_{name}_{i}.pt")

    # Save normalizer and metrics
    torch.save({
        'normalizer_stats': {
            'input_stats': normalizer.input_stats,
            'output_stats': normalizer.output_stats,
        },
        'config': config,
        'n_models_per_dataset': len(models)
    }, save_dir / "shared_data.pt")

    with open(save_dir / "metrics.json", 'w') as f:
        json.dump(all_metrics, f, indent=2)

    # Save training histories for learning curves
    with open(save_dir / "training_history.json", 'w') as f:
        json.dump(all_histories, f, indent=2)

    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)

    # Final summary
    print("\nFinal Results Summary:")
    print("-"*70)
    for name, metrics in all_metrics.items():
        print(f"\n{name}:")
        print(f"  Overall: MSE={metrics['overall']['mse']:.2f}, "
              f"MAE={metrics['overall']['mae']:.2f}, R²={metrics['overall']['r2']:.3f}")
        for col, m in metrics['per_output'].items():
            print(f"  {col}: RMSE={m['rmse']:.2f}, R²={m['r2']:.3f}, r={m['pearson_r']:.3f}")

    return all_models, normalizer, all_metrics


if __name__ == "__main__":
    main()
