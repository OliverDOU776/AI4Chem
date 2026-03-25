#!/usr/bin/env python3
"""Run EXP-07 physics calibration diagnostics (violations + distortion)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data_io.normalizer import DataNormalizer
from src.model.chem_moe import ChemMoE
from src.rules.hard import project_chem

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
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument(
        "--gate-mask-mode",
        choices=["mask", "zeros"],
        default="mask",
        help="Use target-mask inputs for gate or zero them out.",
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


def compute_constraints(
    preds: np.ndarray,
    preds_norm: np.ndarray,
    tol: float,
    norm_scale: float,
) -> Dict[str, np.ndarray]:
    idx = {name: MODEL_TARGETS.index(name) for name in MODEL_TARGETS}
    liquid = preds[:, idx["Liquid"]]
    gasoline = preds[:, idx["Gasoline range hydrocarbons (C5-C12)"]]
    diesel = preds[:, idx["Diesel range hydrocarbons (C13-C20)"]]
    wax = preds[:, idx["Wax (>C21)"]]
    aromatics = preds[:, idx["Aromatics"]]
    btx = preds[:, idx["BTX"]]
    styrene = preds[:, idx["Styrene"]]

    non_neg = np.any(preds < -tol, axis=1)
    norm_tol = tol / max(norm_scale, 1e-6)
    total_sum = preds_norm.sum(axis=1)
    mass_balance = total_sum > 1.0 + norm_tol
    liquid_cuts = np.abs(gasoline + diesel + wax - liquid) > tol
    aromatics_lower = btx + styrene
    aromatics_hierarchy = (aromatics - liquid > tol) | (aromatics_lower - aromatics > tol)

    return {
        "non_negativity": non_neg,
        "mass_balance": mass_balance,
        "liquid_cuts": liquid_cuts,
        "aromatics_hierarchy": aromatics_hierarchy,
    }


def summarize_violations(
    fold: int | str,
    violations: Dict[str, np.ndarray],
    sample_count: int,
    stage: str,
) -> List[Dict[str, object]]:
    rows = []
    for name, mask in violations.items():
        rows.append(
            {
                "fold": fold,
                "stage": stage,
                "constraint": name,
                "violation_rate": float(np.mean(mask)) if sample_count else np.nan,
                "sample_count": sample_count,
            }
        )
    return rows


def plot_physics_figure(
    violations_df: pd.DataFrame,
    distortion_df: pd.DataFrame,
    out_path: Path,
) -> None:
    summary = (
        violations_df[violations_df["fold"] == "all"]
        .pivot(index="constraint", columns="stage", values="violation_rate")
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: violation rates
    x = np.arange(len(summary))
    pre = summary["pre"].values
    post = summary["post"].values
    width = 0.35
    axes[0].bar(x - width / 2, pre, width, label="Pre", color="#d95f02")
    axes[0].bar(x + width / 2, post, width, label="Post", color="#1b9e77")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["constraint"], rotation=30, ha="right")
    axes[0].set_ylabel("Violation rate")
    axes[0].set_title("Constraint violations")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: distortion (mean abs per target)
    distortion_sorted = distortion_df[distortion_df["target"] != "overall"].copy()
    distortion_sorted = distortion_sorted.sort_values("mean_abs_diff", ascending=False)
    axes[1].bar(
        distortion_sorted["target"],
        distortion_sorted["mean_abs_diff"],
        color="#7570b3",
    )
    axes[1].set_xticks(np.arange(len(distortion_sorted)))
    axes[1].set_xticklabels(distortion_sorted["target"], rotation=45, ha="right")
    axes[1].set_ylabel("Mean |Δ| (wt.%)")
    axes[1].set_title("Calibration distortion")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    run_dir = Path(args.run_dir)
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    config = json.loads(config_path.read_text())

    output_norm = config.get("output_norm", "global")
    encoder_dim = int(config.get("encoder_dim", 256))
    gate_input_dim = int(config.get("gate_input_dim", MASK_DIM))
    gate_temperature = float(config.get("gate_temperature", 2.0))
    expert_activation = config.get("expert_activation", "linear")

    data_dir = Path(args.data_dir)
    splits_dir = Path(args.splits_dir)
    results_dir = Path(args.results_dir)

    df = pd.read_csv(data_dir / "processed" / f"{args.dataset_version}.csv")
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

    violations_rows = []
    pre_all = []
    post_all = []
    pre_norm_all = []
    post_norm_all = []

    for fold in folds:
        fold_data = build_fold_data(df, assignments, fold)
        normalizer, output_min, output_max = build_normalizer(
            pd.concat([fold_data.X_train, fold_data.y_train], axis=1),
            output_norm,
        )

        X_test = normalize_inputs(
            fold_data.X_test.values, normalizer, fold_data.mask_test
        )
        gate_mask_test = (
            np.zeros((len(fold_data.mask_test), gate_input_dim), dtype=np.float32)
            if args.gate_mask_mode == "zeros"
            else (1 - fold_data.mask_test).astype(np.float32)
        )

        model = ChemMoE(
            input_dim=7 + MASK_DIM,
            encoder_dim=encoder_dim,
            gate_input_dim=gate_input_dim,
            temperature=gate_temperature,
            expert_activation=expert_activation,
        )
        state = torch.load(run_dir / f"fold_{fold}.pt", map_location="cpu")
        model.load_state_dict(state["state_dict"])
        model.eval()

        with torch.no_grad():
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
            mask_test = torch.isnan(X_test_tensor).float()
            ps_mask = X_test_tensor[:, 2] > 0
            gate_mask = torch.tensor(gate_mask_test, dtype=torch.float32)
            preds_norm, _ = model(
                X_test_tensor,
                mask_test,
                ps_mask,
                gate_mask=gate_mask,
            )
            preds_norm = preds_norm.cpu().numpy()

        preds_pre = denormalize_outputs(preds_norm, output_min, output_max)
        preds_post_norm = project_chem(torch.tensor(preds_norm), model.col_idx).cpu().numpy()
        preds_post = denormalize_outputs(preds_post_norm, output_min, output_max)

        pre_all.append(preds_pre)
        post_all.append(preds_post)
        pre_norm_all.append(preds_norm)
        post_norm_all.append(preds_post_norm)

        norm_scale = float(output_max[0] - output_min[0])
        pre_violations = compute_constraints(preds_pre, preds_norm, args.tolerance, norm_scale)
        post_violations = compute_constraints(preds_post, preds_post_norm, args.tolerance, norm_scale)
        sample_count = len(preds_pre)
        violations_rows.extend(
            summarize_violations(fold, pre_violations, sample_count, "pre")
        )
        violations_rows.extend(
            summarize_violations(fold, post_violations, sample_count, "post")
        )

    pre_all = np.vstack(pre_all)
    post_all = np.vstack(post_all)
    pre_norm_all = np.vstack(pre_norm_all)
    post_norm_all = np.vstack(post_norm_all)

    norm_scale = float(output_max[0] - output_min[0])
    overall_pre = compute_constraints(pre_all, pre_norm_all, args.tolerance, norm_scale)
    overall_post = compute_constraints(post_all, post_norm_all, args.tolerance, norm_scale)
    violations_rows.extend(
        summarize_violations("all", overall_pre, len(pre_all), "pre")
    )
    violations_rows.extend(
        summarize_violations("all", overall_post, len(post_all), "post")
    )

    violations_df = pd.DataFrame(violations_rows)

    distortion = np.abs(post_all - pre_all)
    distortion_rows = []
    for idx, target in enumerate(MODEL_TARGETS):
        vals = distortion[:, idx]
        distortion_rows.append(
            {
                "target": MODEL_TO_CANON[target],
                "mean_abs_diff": float(np.mean(vals)),
                "median_abs_diff": float(np.median(vals)),
                "p90_abs_diff": float(np.percentile(vals, 90)),
                "max_abs_diff": float(np.max(vals)),
            }
        )
    distortion_rows.append(
        {
            "target": "overall",
            "mean_abs_diff": float(np.mean(distortion)),
            "median_abs_diff": float(np.median(distortion)),
            "p90_abs_diff": float(np.percentile(distortion, 90)),
            "max_abs_diff": float(np.max(distortion)),
        }
    )
    distortion_df = pd.DataFrame(distortion_rows)

    run_id = run_dir.name.replace("model_weights_", "").replace(f"_{args.split_version}", "")
    violations_path = (
        results_dir
        / "tables"
        / f"physics_violations_{args.dataset_version}_{args.split_version}_{run_id}.csv"
    )
    distortion_path = (
        results_dir
        / "tables"
        / f"calibration_distortion_{args.dataset_version}_{args.split_version}_{run_id}.csv"
    )
    violations_path.parent.mkdir(parents=True, exist_ok=True)
    violations_df.to_csv(violations_path, index=False)
    distortion_df.to_csv(distortion_path, index=False)

    fig_path = (
        results_dir
        / "figures"
        / f"fig_physics_calibration_{args.dataset_version}_{args.split_version}_{run_id}.pdf"
    )
    plot_physics_figure(violations_df, distortion_df, fig_path)

    print(f"Wrote physics violations: {violations_path}")
    print(f"Wrote calibration distortion: {distortion_path}")
    print(f"Wrote physics calibration figure: {fig_path}")


if __name__ == "__main__":
    main()
