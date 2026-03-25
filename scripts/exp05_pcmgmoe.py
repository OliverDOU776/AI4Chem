#!/usr/bin/env python3
"""Train and evaluate PC-MG-MoE on leakage-free splits (EXP-05)."""

from __future__ import annotations

import argparse
import sys
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.model.chem_moe import ChemMoE
from src.data_io.normalizer import DataNormalizer

SEED = 42
CANON_INPUTS = ["PE", "PP", "PS", "PVC", "OTHER", "temperature_c", "catalyst"]
CANON_TARGETS = [
    "gas",
    "liquid",
    "solid",
    "gasoline_range",
    "diesel_range",
    "wax",
    "aromatics",
    "btx",
    "styrene",
]
MODEL_TARGETS = [
    "Liquid",
    "Gas",
    "Solid",
    "Gasoline range hydrocarbons (C5-C12)",
    "Diesel range hydrocarbons (C13-C20)",
    "Wax (>C21)",
    "Aromatics",
    "BTX",
    "Styrene",
]
CANON_TO_MODEL = dict(zip(CANON_TARGETS, MODEL_TARGETS))
MODEL_TO_CANON = dict(zip(MODEL_TARGETS, CANON_TARGETS))
MASK_DIM = len(CANON_TARGETS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--split-type", choices=["group", "random"], default="group")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--encoder-dim", type=int, default=256)
    parser.add_argument("--lambda-soft", type=float, default=0.1)
    parser.add_argument("--lambda-balance", type=float, default=0.01)
    parser.add_argument("--lambda-constraints", type=float, default=0.1)
    parser.add_argument("--lambda-gate", type=float, default=0.1)
    parser.add_argument(
        "--output-norm",
        choices=["global", "per-target"],
        default="global",
        help="Output normalization scheme.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gate-temperature", type=float, default=2.0)
    parser.add_argument(
        "--expert-activation",
        choices=["sigmoid", "linear"],
        default="sigmoid",
        help="Activation for expert heads.",
    )
    parser.add_argument(
        "--gate-mode",
        choices=["learned", "mask"],
        default="learned",
        help="learned uses MASGate; mask uses target-mask routing.",
    )
    parser.add_argument(
        "--gate-input-dim",
        type=int,
        default=len(CANON_TARGETS),
        help="Mask length passed to MASGate (use target missingness).",
    )
    parser.add_argument(
        "--gate-mask-mode",
        choices=["mask", "zeros"],
        default="mask",
        help="Use target-mask inputs for gate or zero them out.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Apply per-target linear calibration using validation data.",
    )
    parser.add_argument(
        "--clip-output",
        action="store_true",
        help="Clip normalized predictions to [0, 1] before denormalization.",
    )
    parser.add_argument(
        "--project-output",
        action="store_true",
        help="Apply hard chemical projection to normalized outputs.",
    )
    parser.add_argument(
        "--shrink-to-mean",
        action="store_true",
        help="Shrink predictions toward training mean using validation-tuned weights.",
    )
    parser.add_argument(
        "--shrink-alpha-max",
        type=float,
        default=1.0,
        help="Maximum shrink weight when using --shrink-to-mean.",
    )
    parser.add_argument(
        "--shrink-rare-threshold",
        type=int,
        default=0,
        help="If >0, force shrink-to-mean for targets with fewer observations.",
    )
    parser.add_argument(
        "--fallback-models",
        default="",
        help="Comma-separated baseline models for per-target fallback (svr,rf).",
    )
    parser.add_argument(
        "--fallback-metric",
        choices=["r2", "mse", "mae"],
        default="r2",
        help="Metric to select fallback predictions on validation data.",
    )
    parser.add_argument(
        "--fallback-min-delta",
        type=float,
        default=0.0,
        help="Minimum improvement over PC-MG-MoE to use fallback predictions.",
    )
    parser.add_argument(
        "--force-fallback-targets",
        default="",
        help="Comma-separated canonical targets to always use fallback predictions.",
    )
    return parser.parse_args()


@dataclass
class FoldData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.DataFrame
    y_val: pd.DataFrame
    y_test: pd.DataFrame
    mask_train: np.ndarray
    mask_val: np.ndarray
    mask_test: np.ndarray


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_inputs(
    values: np.ndarray, normalizer: DataNormalizer, mask_present: np.ndarray
) -> np.ndarray:
    stats = normalizer.input_stats
    x = values.copy().astype(np.float32)

    # Percentages
    x[:, :5] = x[:, :5] / 100.0

    # Temperature
    temp_mean = stats["temp_mean"]
    temp_std = stats["temp_std"]
    x[:, 5] = (x[:, 5] - temp_mean) / temp_std

    mask_present = mask_present.astype(np.float32)
    return np.concatenate([x, mask_present], axis=1)


def normalize_outputs(values: np.ndarray, output_min: np.ndarray, output_max: np.ndarray) -> np.ndarray:
    y = values.copy().astype(np.float32)
    mask = ~np.isnan(y)
    y_norm = np.zeros_like(y, dtype=np.float32)
    denom = (output_max - output_min)
    denom = np.where(denom == 0, 1.0, denom)
    for idx in range(y.shape[1]):
        y_norm[:, idx] = (y[:, idx] - output_min[idx]) / denom[idx]
    y_norm[~mask] = np.nan
    return y_norm


def denormalize_outputs(values: np.ndarray, output_min: np.ndarray, output_max: np.ndarray) -> np.ndarray:
    y = values.copy().astype(np.float32)
    return y * (output_max - output_min) + output_min


def build_normalizer(
    train_df: pd.DataFrame, output_norm: str
) -> Tuple[DataNormalizer, np.ndarray, np.ndarray]:
    normalizer = DataNormalizer()
    dataset = {"train": (train_df, CANON_INPUTS, MODEL_TARGETS)}
    normalizer.fit(dataset)
    if output_norm == "per-target":
        output_min = train_df[MODEL_TARGETS].min(skipna=True).values.astype(np.float32)
        output_max = train_df[MODEL_TARGETS].max(skipna=True).values.astype(np.float32)
    else:
        output_min = np.full(len(MODEL_TARGETS), normalizer.output_stats["min"], dtype=np.float32)
        output_max = np.full(len(MODEL_TARGETS), normalizer.output_stats["max"], dtype=np.float32)
    return normalizer, output_min, output_max


def build_fold_data(
    df: pd.DataFrame, assignments: pd.DataFrame, fold: int
) -> FoldData:
    merged = df.merge(assignments, on="experiment_id", how="inner")
    train = merged[merged["fold"] != fold].copy()
    test = merged[merged["fold"] == fold].copy()

    # Split train into train/val
    rng = np.random.default_rng(SEED)
    indices = np.arange(len(train))
    rng.shuffle(indices)
    val_size = max(1, int(0.1 * len(train)))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_df = train.iloc[train_idx]
    val_df = train.iloc[val_idx]

    X_train = train_df[CANON_INPUTS]
    X_val = val_df[CANON_INPUTS]
    X_test = test[CANON_INPUTS]

    y_train = train_df[MODEL_TARGETS]
    y_val = val_df[MODEL_TARGETS]
    y_test = test[MODEL_TARGETS]

    mask_train = np.vstack(train_df["mask_9"].str.split(",").apply(lambda x: [int(i) for i in x]).values)
    mask_val = np.vstack(val_df["mask_9"].str.split(",").apply(lambda x: [int(i) for i in x]).values)
    mask_test = np.vstack(test["mask_9"].str.split(",").apply(lambda x: [int(i) for i in x]).values)

    return FoldData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        mask_train=mask_train,
        mask_val=mask_val,
        mask_test=mask_test,
    )


class MoEDataset(torch.utils.data.Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, gate_mask: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.missing_mask = torch.isnan(self.X).float()
        self.ps_mask = self.X[:, 2] > 0
        self.gate_mask = torch.tensor(gate_mask, dtype=torch.float32)
        self.present_mask = 1.0 - self.gate_mask

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.X[idx],
            "y": self.y[idx],
            "missing_mask": self.missing_mask[idx],
            "ps_mask": self.ps_mask[idx],
            "gate_mask": self.gate_mask[idx],
            "present_mask": self.present_mask[idx],
        }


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


def train_fold(
    fold_data: FoldData,
    args: argparse.Namespace,
    device: torch.device,
    run_dir: Path,
    fold: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, float]]:
    normalizer, output_min, output_max = build_normalizer(
        pd.concat([fold_data.X_train, fold_data.y_train], axis=1),
        args.output_norm,
    )

    X_train = normalize_inputs(fold_data.X_train.values, normalizer, fold_data.mask_train)
    X_val = normalize_inputs(fold_data.X_val.values, normalizer, fold_data.mask_val)
    X_test = normalize_inputs(fold_data.X_test.values, normalizer, fold_data.mask_test)

    y_train = normalize_outputs(fold_data.y_train.values, output_min, output_max)
    y_val = normalize_outputs(fold_data.y_val.values, output_min, output_max)
    y_test = normalize_outputs(fold_data.y_test.values, output_min, output_max)
    train_mean = np.nanmean(y_train, axis=0).astype(np.float32)
    train_val_mean = np.nanmean(
        np.vstack([y_train, y_val]), axis=0
    ).astype(np.float32)

    if args.gate_mask_mode == "zeros":
        gate_mask_train = np.zeros((len(fold_data.mask_train), args.gate_input_dim), dtype=np.float32)
        gate_mask_val = np.zeros((len(fold_data.mask_val), args.gate_input_dim), dtype=np.float32)
        gate_mask_test = np.zeros((len(fold_data.mask_test), args.gate_input_dim), dtype=np.float32)
    else:
        gate_mask_train = (1 - fold_data.mask_train).astype(np.float32)
        gate_mask_val = (1 - fold_data.mask_val).astype(np.float32)
        gate_mask_test = (1 - fold_data.mask_test).astype(np.float32)

    train_ds = MoEDataset(X_train, y_train, gate_mask_train)
    val_ds = MoEDataset(X_val, y_val, gate_mask_val)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False
    )

    model = ChemMoE(
        input_dim=7 + MASK_DIM,
        encoder_dim=args.encoder_dim,
        gate_input_dim=args.gate_input_dim,
        temperature=args.gate_temperature,
        expert_activation=args.expert_activation,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_loss = float("inf")
    best_state = None
    patience_left = args.patience

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        batches = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["missing_mask"].to(device)
            ps_mask = batch["ps_mask"].to(device)
            present_mask = batch["present_mask"].to(device)

            optimizer.zero_grad()
            gate_mask = batch["gate_mask"].to(device)
            alpha_override = None
            if args.gate_mode == "mask":
                alpha_override = gate_targets_from_mask(present_mask)
            y_pred, alpha_soft = model(
                x,
                mask,
                ps_mask,
                gate_mask=gate_mask,
                alpha_override=alpha_override,
            )
            losses = model.compute_loss(
                y_pred,
                y,
                alpha_soft,
                ps_mask,
                lambda_soft=args.lambda_soft,
                lambda_balance=args.lambda_balance,
                lambda_constraints=args.lambda_constraints,
                mse_mode="target",
            )
            gate_target = gate_targets_from_mask(present_mask)
            gate_loss = F.kl_div(
                torch.log(alpha_soft + 1e-8),
                gate_target,
                reduction="batchmean",
            )
            total_loss = losses["total"] + args.lambda_gate * gate_loss
            total_loss.backward()
            optimizer.step()
            train_loss += float(total_loss.item())
            batches += 1

        train_loss /= max(1, batches)

        model.eval()
        val_loss = 0.0
        batches = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                mask = batch["missing_mask"].to(device)
                ps_mask = batch["ps_mask"].to(device)
                present_mask = batch["present_mask"].to(device)
                gate_mask = batch["gate_mask"].to(device)
                alpha_override = None
                if args.gate_mode == "mask":
                    alpha_override = gate_targets_from_mask(present_mask)
                y_pred, alpha_soft = model(
                    x,
                    mask,
                    ps_mask,
                    gate_mask=gate_mask,
                    alpha_override=alpha_override,
                )
                losses = model.compute_loss(
                    y_pred,
                    y,
                    alpha_soft,
                    ps_mask,
                    lambda_soft=args.lambda_soft,
                    lambda_balance=args.lambda_balance,
                    lambda_constraints=args.lambda_constraints,
                    mse_mode="target",
                )
                gate_target = gate_targets_from_mask(present_mask)
                gate_loss = F.kl_div(
                    torch.log(alpha_soft + 1e-8),
                    gate_target,
                    reduction="batchmean",
                )
                val_loss += float((losses["total"] + args.lambda_gate * gate_loss).item())
                batches += 1

        val_loss /= max(1, batches)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    calib_slopes = np.ones(len(MODEL_TARGETS), dtype=np.float32)
    calib_intercepts = np.zeros(len(MODEL_TARGETS), dtype=np.float32)
    shrink_weights = np.ones(len(MODEL_TARGETS), dtype=np.float32)
    preds_val = None

    if args.calibrate or args.shrink_to_mean or args.fallback_models:
        model.eval()
        with torch.no_grad():
            X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
            mask_val = torch.isnan(X_val_tensor).float()
            ps_mask_val = X_val_tensor[:, 2] > 0
            gate_mask_val = torch.tensor(gate_mask_val, dtype=torch.float32).to(device)
            alpha_override = None
            if args.gate_mode == "mask":
                alpha_override = gate_targets_from_mask(
                    torch.tensor(fold_data.mask_val, dtype=torch.float32).to(device)
                )
            preds_val, _ = model(
                X_val_tensor,
                mask_val,
                ps_mask_val,
                gate_mask=gate_mask_val,
                alpha_override=alpha_override,
            )
            preds_val = preds_val.cpu().numpy()

    if args.calibrate:
        for idx in range(len(MODEL_TARGETS)):
            y_val_target = y_val[:, idx]
            mask = ~np.isnan(y_val_target)
            if mask.sum() < 2:
                continue
            if args.shrink_rare_threshold > 0:
                train_count = int(np.sum(~np.isnan(y_train[:, idx])))
                if train_count < args.shrink_rare_threshold:
                    shrink_weights[idx] = 0.0
                    continue
            x = preds_val[mask, idx]
            y = y_val_target[mask]
            x_mean = x.mean()
            y_mean = y.mean()
            denom = np.sum((x - x_mean) ** 2)
            if denom < 1e-8:
                continue
            slope = np.sum((x - x_mean) * (y - y_mean)) / denom
            intercept = y_mean - slope * x_mean
            calib_slopes[idx] = float(slope)
            calib_intercepts[idx] = float(intercept)

    if args.shrink_to_mean:
        for idx in range(len(MODEL_TARGETS)):
            y_val_target = y_val[:, idx]
            mask = ~np.isnan(y_val_target)
            if mask.sum() < 2:
                continue
            x = preds_val[mask, idx]
            y = y_val_target[mask]
            mean = train_val_mean[idx]
            x_centered = x - mean
            y_centered = y - mean
            denom = np.sum(x_centered ** 2)
            if denom < 1e-8:
                shrink_weights[idx] = 0.0
                continue
            alpha = np.sum(x_centered * y_centered) / denom
            max_alpha = float(np.clip(args.shrink_alpha_max, 0.0, 1.0))
            shrink_weights[idx] = float(np.clip(alpha, 0.0, max_alpha))
            try:
                r2_val = r2_score(y, x)
            except ValueError:
                r2_val = -1.0
            if r2_val < 0.0:
                shrink_weights[idx] = 0.0

    # Save fold weights
    fold_path = run_dir / f"fold_{fold}.pt"
    torch.save({"state_dict": model.state_dict()}, fold_path)

    # Evaluate
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        mask_test = torch.isnan(X_test_tensor).float()
        ps_mask = X_test_tensor[:, 2] > 0
        gate_mask = torch.tensor(gate_mask_test, dtype=torch.float32).to(device)
        alpha_override = None
        if args.gate_mode == "mask":
            alpha_override = gate_targets_from_mask(
                torch.tensor(fold_data.mask_test, dtype=torch.float32).to(device)
            )
        preds_norm, _ = model(
            X_test_tensor,
            mask_test,
            ps_mask,
            gate_mask=gate_mask,
            alpha_override=alpha_override,
        )
        preds = preds_norm.cpu().numpy()

    if args.calibrate:
        preds = preds * calib_slopes + calib_intercepts

    if args.shrink_to_mean:
        preds = preds * shrink_weights + train_val_mean * (1.0 - shrink_weights)

    preds_val_adj = None
    if preds_val is not None:
        preds_val_adj = preds_val.copy()
        if args.calibrate:
            preds_val_adj = preds_val_adj * calib_slopes + calib_intercepts
        if args.shrink_to_mean:
            preds_val_adj = preds_val_adj * shrink_weights + train_val_mean * (1.0 - shrink_weights)
        if args.clip_output:
            preds_val_adj = np.clip(preds_val_adj, 0.0, 1.0)
        if args.project_output:
            preds_val_tensor = torch.tensor(preds_val_adj, dtype=torch.float32)
            preds_val_adj = model.projector(preds_val_tensor).cpu().numpy()

    if args.clip_output:
        preds = np.clip(preds, 0.0, 1.0)

    if args.project_output:
        preds_tensor = torch.tensor(preds, dtype=torch.float32)
        preds = model.projector(preds_tensor).cpu().numpy()

    preds = denormalize_outputs(preds, output_min, output_max)
    preds_val_raw = None
    if preds_val_adj is not None:
        preds_val_raw = denormalize_outputs(preds_val_adj, output_min, output_max)

    fallback_models = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
    if fallback_models:
        force_targets = {
            t.strip() for t in args.force_fallback_targets.split(",") if t.strip()
        }
        model_constructors = {}
        if "svr" in fallback_models:
            model_constructors["svr"] = lambda: SVR()
        if "rf" in fallback_models:
            model_constructors["rf"] = lambda: RandomForestRegressor(
                n_estimators=200, random_state=SEED
            )
        if "extra" in fallback_models:
            model_constructors["extra"] = lambda: ExtraTreesRegressor(
                n_estimators=300, random_state=SEED
            )

        scaler = StandardScaler().fit(fold_data.X_train.values)
        X_train_scaled = scaler.transform(fold_data.X_train.values)
        X_val_scaled = scaler.transform(fold_data.X_val.values)
        X_test_scaled = scaler.transform(fold_data.X_test.values)

        for idx, target in enumerate(MODEL_TARGETS):
            y_train_target = fold_data.y_train[target].values
            y_val_target = fold_data.y_val[target].values
            y_test_target = fold_data.y_test[target].values

            train_mask = ~np.isnan(y_train_target)
            val_mask = ~np.isnan(y_val_target)
            test_mask = ~np.isnan(y_test_target)

            if train_mask.sum() < 2 or val_mask.sum() < 2 or test_mask.sum() < 2:
                continue

            best_model = None
            best_metric = None
            moe_val_pred = preds_val_raw[val_mask, idx] if preds_val_raw is not None else None
            moe_metrics = None
            if moe_val_pred is not None:
                moe_metrics = compute_metrics(y_val_target[val_mask], moe_val_pred)

            for name, ctor in model_constructors.items():
                model_fallback = ctor()
                model_fallback.fit(X_train_scaled[train_mask], y_train_target[train_mask])
                val_pred = model_fallback.predict(X_val_scaled[val_mask])
                test_pred = model_fallback.predict(X_test_scaled[:,])

                metrics = compute_metrics(y_val_target[val_mask], val_pred)
                metric_value = metrics[args.fallback_metric]

                if best_metric is None:
                    best_metric = metric_value
                    best_model = (model_fallback, test_pred)
                else:
                    if args.fallback_metric == "r2":
                        if metric_value > best_metric:
                            best_metric = metric_value
                            best_model = (model_fallback, test_pred)
                    else:
                        if metric_value < best_metric:
                            best_metric = metric_value
                            best_model = (model_fallback, test_pred)

            if best_model is None or moe_metrics is None:
                continue

            moe_metric_value = moe_metrics[args.fallback_metric]
            use_fallback = False
            if args.fallback_metric == "r2":
                if best_metric - moe_metric_value > args.fallback_min_delta:
                    use_fallback = True
            else:
                if moe_metric_value - best_metric > args.fallback_min_delta:
                    use_fallback = True

            if use_fallback:
                preds[:, idx] = best_model[1]
            elif MODEL_TO_CANON[target] in force_targets and best_model is not None:
                preds[:, idx] = best_model[1]

    per_target = {}
    for idx, target in enumerate(MODEL_TARGETS):
        canon = MODEL_TO_CANON[target]
        y_true = fold_data.y_test[target].values
        y_pred = preds[:, idx]
        mask = ~np.isnan(y_true)
        per_target[canon] = compute_metrics(y_true[mask], y_pred[mask])

    aggregate = {
        metric: np.nanmean([vals[metric] for vals in per_target.values()])
        for metric in ["mse", "mae", "r2"]
    }

    return per_target, aggregate, {
        "val_loss": best_loss,
        "train_samples": len(fold_data.X_train),
        "test_samples": len(fold_data.X_test),
    }


def gate_targets_from_mask(mask_present: torch.Tensor) -> torch.Tensor:
    # mask_present shape: (B, 9) in CANON_TARGETS order
    # Expert target indices in CANON_TARGETS order
    expert_targets = [
        [0, 1, 2],        # gas, liquid, solid
        [1, 3, 4, 5],     # liquid, gasoline, diesel, wax
        [1, 6],           # liquid, aromatics
        [1, 7, 8],        # liquid, btx, styrene
    ]

    scores = []
    for indices in expert_targets:
        scores.append(mask_present[:, indices].mean(dim=1))
    scores = torch.stack(scores, dim=1)
    scores = scores / scores.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return scores


def run_experiment(args: argparse.Namespace) -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    splits_dir = Path(args.splits_dir)
    results_dir = Path(args.results_dir)

    dataset_path = data_dir / "processed" / f"{args.dataset_version}.csv"
    df = pd.read_csv(dataset_path)

    # Rename target columns to model expected names
    df = df.copy()
    for canon, model_name in CANON_TO_MODEL.items():
        df[model_name] = df[canon]

    assignments_path = (
        splits_dir
        / f"{args.split_type}_splits"
        / args.split_version
        / "fold_assignments.csv"
    )
    assignments = pd.read_csv(assignments_path)

    folds = sorted(assignments["fold"].unique())

    run_id = datetime.utcnow().strftime("%Y%m%d-%H%M")
    run_dir = results_dir / "artifacts" / f"model_weights_{run_id}_{args.split_version}"
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(vars(args), indent=2))

    per_fold_rows = []
    per_target_rows = []

    for fold in folds:
        fold_data = build_fold_data(df, assignments, fold)
        per_target, aggregate, fold_meta = train_fold(
            fold_data, args, device, run_dir, fold
        )
        per_fold_rows.append(
            {
                "fold": int(fold),
                "mse": aggregate["mse"],
                "mae": aggregate["mae"],
                "r2": aggregate["r2"],
                **fold_meta,
            }
        )

        for target, metrics in per_target.items():
            per_target_rows.append(
                {
                    "fold": int(fold),
                    "target": target,
                    "mse": metrics["mse"],
                    "mae": metrics["mae"],
                    "r2": metrics["r2"],
                }
            )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_target_df = pd.DataFrame(per_target_rows)

    summary = {
        "mse_mean": per_fold_df["mse"].mean(),
        "mse_std": per_fold_df["mse"].std(),
        "mae_mean": per_fold_df["mae"].mean(),
        "mae_std": per_fold_df["mae"].std(),
        "r2_mean": per_fold_df["r2"].mean(),
        "r2_std": per_fold_df["r2"].std(),
    }

    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        metrics_dir
        / f"pcmgmoe_{args.split_type}_{args.dataset_version}_{args.split_version}.csv"
    )
    per_fold_path = (
        metrics_dir
        / f"pcmgmoe_{args.split_type}_per_fold_{args.dataset_version}_{args.split_version}.csv"
    )
    per_target_path = (
        metrics_dir
        / f"pcmgmoe_{args.split_type}_per_target_{args.dataset_version}_{args.split_version}.csv"
    )

    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    per_fold_df.to_csv(per_fold_path, index=False)
    per_target_df.to_csv(per_target_path, index=False)

    print(f"Wrote PC-MG-MoE summary: {summary_path}")
    print(f"Wrote PC-MG-MoE per-fold: {per_fold_path}")
    print(f"Wrote PC-MG-MoE per-target: {per_target_path}")
    print(f"Saved model weights to: {run_dir}")


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
