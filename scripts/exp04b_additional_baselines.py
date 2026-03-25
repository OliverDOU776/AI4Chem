#!/usr/bin/env python3
"""Run XGBoost and CatBoost baselines using the same source-grouped 5-fold split."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

SEED = 42

CANON_INPUTS = ["PE", "PP", "PS", "PVC", "OTHER", "temperature_c", "catalyst"]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SPLITS_DIR = BASE_DIR / "splits"
RESULTS_DIR = BASE_DIR / "results"

DATASET_VERSION = "pppyro_v0.2.1"
SPLIT_VERSION = "split_group_pppyro_v0.2.1_v1"


def load_targets() -> List[str]:
    target_index = pd.read_csv(DATA_DIR / "dictionaries" / "target_index.csv")
    return target_index["target"].tolist()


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


def evaluate_model(
    model_name: str,
    model_ctor,
    X_train: np.ndarray,
    y_train: pd.DataFrame,
    X_test: np.ndarray,
    y_test: pd.DataFrame,
    targets: List[str],
    scaler: StandardScaler,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Train a multi-output model with mean imputation, evaluate on observed targets only."""
    X_tr = scaler.transform(X_train)
    X_te = scaler.transform(X_test)

    # Mean-impute missing targets for training
    y_tr = y_train.copy()
    target_means = y_tr.mean(skipna=True).fillna(0.0)
    y_tr = y_tr.fillna(target_means)

    per_target = {}
    # Train one model per target (same as RF/GB baselines — per-target fit with drop missing)
    for target in targets:
        train_mask = y_train[target].notna().values
        test_mask = y_test[target].notna().values

        if train_mask.sum() < 2 or test_mask.sum() < 2:
            per_target[target] = {"mse": np.nan, "mae": np.nan, "r2": np.nan}
            continue

        y_tr_t = y_train.loc[train_mask, target].values
        y_te_t = y_test.loc[test_mask, target].values
        X_tr_t = X_tr[train_mask]
        X_te_t = X_te[test_mask]

        model = model_ctor()
        model.fit(X_tr_t, y_tr_t)
        preds = model.predict(X_te_t)
        per_target[target] = compute_metrics(y_te_t, preds)

    aggregate = {
        metric: np.nanmean([vals[metric] for vals in per_target.values()])
        for metric in ["mse", "mae", "r2"]
    }
    return per_target, aggregate


def main() -> None:
    # Load data
    dataset_path = DATA_DIR / "processed" / f"{DATASET_VERSION}.csv"
    df = pd.read_csv(dataset_path)
    targets = load_targets()

    fold_path = SPLITS_DIR / "group_splits" / SPLIT_VERSION / "fold_assignments.csv"
    fold_assignments = pd.read_csv(fold_path)

    folds = sorted(fold_assignments["fold"].unique())

    model_specs = {
        "XGBoost": lambda: XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        ),
        "CatBoost": lambda: CatBoostRegressor(
            iterations=200,
            depth=6,
            learning_rate=0.1,
            random_seed=SEED,
            verbose=0,
        ),
    }

    per_fold_rows = []

    for fold in folds:
        merged = df.merge(fold_assignments, on="experiment_id", how="inner")
        train = merged[merged["fold"] != fold]
        test = merged[merged["fold"] == fold]

        X_train = train[CANON_INPUTS].values
        X_test = test[CANON_INPUTS].values
        y_train = train[targets].reset_index(drop=True)
        y_test = test[targets].reset_index(drop=True)

        scaler = StandardScaler().fit(X_train)

        for model_name, model_ctor in model_specs.items():
            print(f"  Fold {fold} | {model_name} ...")
            per_target, aggregate = evaluate_model(
                model_name, model_ctor,
                X_train, y_train, X_test, y_test,
                targets, scaler,
            )

            per_fold_rows.append({
                "model": model_name,
                "fold": int(fold),
                "mse": aggregate["mse"],
                "mae": aggregate["mae"],
                "r2": aggregate["r2"],
                "missing_target_handling": "per-target fit (drop missing targets)",
            })

    per_fold_df = pd.DataFrame(per_fold_rows)

    # Build summary (mean +/- std across folds)
    summary_rows = []
    for model_name in per_fold_df["model"].unique():
        subset = per_fold_df[per_fold_df["model"] == model_name]
        summary_rows.append({
            "model": model_name,
            "mse_mean": subset["mse"].mean(),
            "mse_std": subset["mse"].std(),
            "mae_mean": subset["mae"].mean(),
            "mae_std": subset["mae"].std(),
            "r2_mean": subset["r2"].mean(),
            "r2_std": subset["r2"].std(),
            "missing_target_handling": subset["missing_target_handling"].iloc[0],
        })
    summary_df = pd.DataFrame(summary_rows)

    # Save results
    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_path = metrics_dir / f"additional_baselines_group_{DATASET_VERSION}_{SPLIT_VERSION}.csv"
    per_fold_path = metrics_dir / f"additional_baselines_group_per_fold_{DATASET_VERSION}_{SPLIT_VERSION}.csv"

    summary_df.to_csv(summary_path, index=False)
    per_fold_df.to_csv(per_fold_path, index=False)

    print(f"\nWrote summary:  {summary_path}")
    print(f"Wrote per-fold: {per_fold_path}")

    print("\n=== Summary Results ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
