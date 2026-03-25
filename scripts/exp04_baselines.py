#!/usr/bin/env python3
"""Run baseline suite for EXP-04 using processed data + split assignments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 42


CANON_INPUTS = ["PE", "PP", "PS", "PVC", "OTHER", "temperature_c", "catalyst"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument(
        "--split-type",
        choices=["group", "random"],
        default="group",
        help="Which split assignments to use.",
    )
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    return parser.parse_args()


def load_targets(data_dir: Path) -> List[str]:
    target_index = pd.read_csv(data_dir / "dictionaries" / "target_index.csv")
    return target_index["target"].tolist()


@dataclass
class FoldData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: pd.DataFrame
    y_test: pd.DataFrame


def make_fold_data(
    df: pd.DataFrame, fold_assignments: pd.DataFrame, fold: int, targets: List[str]
) -> FoldData:
    merged = df.merge(fold_assignments, on="experiment_id", how="inner")
    train = merged[merged["fold"] != fold]
    test = merged[merged["fold"] == fold]

    X_train = train[CANON_INPUTS].values
    X_test = test[CANON_INPUTS].values
    y_train = train[targets]
    y_test = test[targets]

    return FoldData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) < 2:
        return {"mse": np.nan, "mae": np.nan, "r2": np.nan}

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    try:
        r2 = r2_score(y_true, y_pred)
    except ValueError:
        r2 = np.nan
    return {"mse": mse, "mae": mae, "r2": r2}


def train_per_target_model(
    model_ctor,
    X_train: np.ndarray,
    y_train: pd.Series,
    X_test: np.ndarray,
) -> np.ndarray:
    model = model_ctor()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def evaluate_per_target_models(
    model_ctor,
    fold_data: FoldData,
    targets: List[str],
    scaler: StandardScaler,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    per_target = {}

    X_train = scaler.transform(fold_data.X_train)
    X_test = scaler.transform(fold_data.X_test)

    for target in targets:
        train_mask = fold_data.y_train[target].notna().values
        test_mask = fold_data.y_test[target].notna().values

        if train_mask.sum() < 2 or test_mask.sum() < 2:
            per_target[target] = {"mse": np.nan, "mae": np.nan, "r2": np.nan}
            continue

        y_train = fold_data.y_train.loc[train_mask, target].values
        y_test = fold_data.y_test.loc[test_mask, target].values

        X_train_t = X_train[train_mask]
        X_test_t = X_test[test_mask]

        preds = train_per_target_model(model_ctor, X_train_t, y_train, X_test_t)
        per_target[target] = compute_metrics(y_test, preds)

    aggregate = {
        metric: np.nanmean([vals[metric] for vals in per_target.values()])
        for metric in ["mse", "mae", "r2"]
    }
    return per_target, aggregate


def evaluate_mlp_impute(
    fold_data: FoldData,
    targets: List[str],
    scaler: StandardScaler,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    X_train = scaler.transform(fold_data.X_train)
    X_test = scaler.transform(fold_data.X_test)

    y_train = fold_data.y_train.copy()
    target_means = y_train.mean(skipna=True).fillna(0.0)
    y_train = y_train.fillna(target_means)

    model = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        max_iter=500,
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.2,
    )
    model.fit(X_train, y_train.values)
    preds = model.predict(X_test)

    per_target = {}
    for idx, target in enumerate(targets):
        test_mask = fold_data.y_test[target].notna().values
        y_true = fold_data.y_test.loc[test_mask, target].values
        y_pred = preds[test_mask, idx]
        per_target[target] = compute_metrics(y_true, y_pred)

    aggregate = {
        metric: np.nanmean([vals[metric] for vals in per_target.values()])
        for metric in ["mse", "mae", "r2"]
    }
    return per_target, aggregate


class MaskedMLP(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def standardize_targets(y: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = y.mean(skipna=True).values
    means = np.where(np.isnan(means), 0.0, means)
    stds = y.std(skipna=True).values
    stds = np.where(stds == 0, 1.0, stds)
    stds = np.where(np.isnan(stds), 1.0, stds)

    y_array = y.values.astype(np.float32)
    mask = ~np.isnan(y_array)
    y_std = np.zeros_like(y_array, dtype=np.float32)
    for idx in range(y_array.shape[1]):
        y_std[:, idx] = (np.where(mask[:, idx], y_array[:, idx], means[idx]) - means[idx]) / stds[idx]
    y_std[~mask] = 0.0

    return y_std, means, stds


def train_masked_mlp(
    X_train: np.ndarray,
    y_train: pd.DataFrame,
    epochs: int,
    batch_size: int,
    patience: int,
) -> Tuple[MaskedMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(SEED)

    y_std, means, stds = standardize_targets(y_train)
    mask = ~np.isnan(y_train.values)

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_std, dtype=torch.float32)
    mask_tensor = torch.tensor(mask.astype(np.float32), dtype=torch.float32)

    # Train/val split
    n = len(X_tensor)
    indices = torch.randperm(n)
    val_size = max(1, int(0.1 * n))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_ds = torch.utils.data.TensorDataset(
        X_tensor[train_idx], y_tensor[train_idx], mask_tensor[train_idx]
    )
    val_ds = torch.utils.data.TensorDataset(
        X_tensor[val_idx], y_tensor[val_idx], mask_tensor[val_idx]
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )

    model = MaskedMLP(X_train.shape[1], y_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_loss = float("inf")
    best_state = None
    patience_left = patience

    for epoch in range(epochs):
        model.train()
        for xb, yb, mb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = ((preds - yb) ** 2 * mb).sum() / mb.sum().clamp(min=1.0)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            xb, yb, mb = val_ds.tensors
            preds = model(xb)
            val_loss = ((preds - yb) ** 2 * mb).sum() / mb.sum().clamp(min=1.0)

        if val_loss < best_loss - 1e-4:
            best_loss = float(val_loss)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, means, stds


def evaluate_masked_mlp(
    fold_data: FoldData,
    targets: List[str],
    scaler: StandardScaler,
    epochs: int,
    batch_size: int,
    patience: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    X_train = scaler.transform(fold_data.X_train)
    X_test = scaler.transform(fold_data.X_test)

    model, means, stds = train_masked_mlp(
        X_train, fold_data.y_train, epochs, batch_size, patience
    )

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy()
    preds = preds * stds + means

    per_target = {}
    for idx, target in enumerate(targets):
        test_mask = fold_data.y_test[target].notna().values
        y_true = fold_data.y_test.loc[test_mask, target].values
        y_pred = preds[test_mask, idx]
        per_target[target] = compute_metrics(y_true, y_pred)

    aggregate = {
        metric: np.nanmean([vals[metric] for vals in per_target.values()])
        for metric in ["mse", "mae", "r2"]
    }
    return per_target, aggregate


def run_baselines(
    df: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    targets: List[str],
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folds = sorted(fold_assignments["fold"].unique())

    per_fold_rows = []
    per_target_rows = []

    model_specs = {
        "Random Forest": (
            lambda: RandomForestRegressor(
                n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1
            ),
            "per_target",
        ),
        "Gradient Boosting": (
            lambda: GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED
            ),
            "per_target",
        ),
        "Ridge": (lambda: Ridge(alpha=1.0, random_state=SEED), "per_target"),
        "SVR": (lambda: SVR(kernel="rbf", C=1.0, gamma="scale"), "per_target"),
        "MLP (imputation)": (None, "mlp_impute"),
        "MLP (masked loss)": (None, "mlp_masked"),
    }

    for fold in folds:
        fold_data = make_fold_data(df, fold_assignments, fold, targets)
        scaler = StandardScaler().fit(fold_data.X_train)

        for model_name, (model_ctor, mode) in model_specs.items():
            if mode == "per_target":
                per_target, aggregate = evaluate_per_target_models(
                    model_ctor, fold_data, targets, scaler
                )
                missing_handling = "per-target fit (drop missing targets)"
            elif mode == "mlp_impute":
                per_target, aggregate = evaluate_mlp_impute(
                    fold_data, targets, scaler
                )
                missing_handling = "mean-imputed targets"
            elif mode == "mlp_masked":
                per_target, aggregate = evaluate_masked_mlp(
                    fold_data,
                    targets,
                    scaler,
                    args.epochs,
                    args.batch_size,
                    args.patience,
                )
                missing_handling = "masked loss"
            else:
                raise ValueError(f"Unknown mode {mode}")

            per_fold_rows.append(
                {
                    "model": model_name,
                    "fold": int(fold),
                    "mse": aggregate["mse"],
                    "mae": aggregate["mae"],
                    "r2": aggregate["r2"],
                    "missing_target_handling": missing_handling,
                }
            )

            for target, metrics in per_target.items():
                per_target_rows.append(
                    {
                        "model": model_name,
                        "fold": int(fold),
                        "target": target,
                        "mse": metrics["mse"],
                        "mae": metrics["mae"],
                        "r2": metrics["r2"],
                        "missing_target_handling": missing_handling,
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_target_df = pd.DataFrame(per_target_rows)

    summary_rows = []
    for model_name in per_fold_df["model"].unique():
        subset = per_fold_df[per_fold_df["model"] == model_name]
        summary_rows.append(
            {
                "model": model_name,
                "mse_mean": subset["mse"].mean(),
                "mse_std": subset["mse"].std(),
                "mae_mean": subset["mae"].mean(),
                "mae_std": subset["mae"].std(),
                "r2_mean": subset["r2"].mean(),
                "r2_std": subset["r2"].std(),
                "missing_target_handling": subset["missing_target_handling"].iloc[0],
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    per_target_summary = (
        per_target_df.groupby(["model", "target", "missing_target_handling"])
        .agg({"mse": ["mean", "std"], "mae": ["mean", "std"], "r2": ["mean", "std"]})
    )
    per_target_summary.columns = [
        "mse_mean",
        "mse_std",
        "mae_mean",
        "mae_std",
        "r2_mean",
        "r2_std",
    ]
    per_target_summary = per_target_summary.reset_index()

    return summary_df, per_target_summary, per_fold_df


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    splits_dir = Path(args.splits_dir)

    dataset_path = data_dir / "processed" / f"{args.dataset_version}.csv"
    df = pd.read_csv(dataset_path)
    targets = load_targets(data_dir)

    split_folder = (
        splits_dir / f"{args.split_type}_splits" / args.split_version / "fold_assignments.csv"
    )
    fold_assignments = pd.read_csv(split_folder)

    summary_df, per_target_summary, per_fold_df = run_baselines(
        df, fold_assignments, targets, args
    )

    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        metrics_dir
        / f"baselines_{args.split_type}_{args.dataset_version}_{args.split_version}.csv"
    )
    per_target_path = (
        metrics_dir
        / f"baselines_{args.split_type}_per_target_{args.dataset_version}_{args.split_version}.csv"
    )
    per_fold_path = (
        metrics_dir
        / f"baselines_{args.split_type}_per_fold_{args.dataset_version}_{args.split_version}.csv"
    )

    summary_df.to_csv(summary_path, index=False)
    per_target_summary.to_csv(per_target_path, index=False)
    per_fold_df.to_csv(per_fold_path, index=False)

    print(f"Wrote baseline summary: {summary_path}")
    print(f"Wrote baseline per-target: {per_target_path}")
    print(f"Wrote baseline per-fold: {per_fold_path}")


if __name__ == "__main__":
    main()
