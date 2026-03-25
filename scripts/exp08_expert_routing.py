#!/usr/bin/env python3
"""Run EXP-08 expert routing interpretability diagnostics."""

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
    test_meta: pd.DataFrame


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_inputs(
    values: np.ndarray, normalizer: DataNormalizer, mask_present: np.ndarray
) -> np.ndarray:
    stats = normalizer.input_stats
    x = values.copy().astype(np.float32)
    x[:, :5] = x[:, :5] / 100.0
    temp_mean = stats["temp_mean"]
    temp_std = stats["temp_std"]
    x[:, 5] = (x[:, 5] - temp_mean) / temp_std
    mask_present = mask_present.astype(np.float32)
    return np.concatenate([x, mask_present], axis=1)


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
    source_col = "source_id"
    if source_col not in merged.columns:
        if "source_id_x" in merged.columns:
            source_col = "source_id_x"
        elif "source_id_y" in merged.columns:
            source_col = "source_id_y"
        else:
            raise KeyError("source_id not found after merge")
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
    test_meta = test[["experiment_id", source_col, "regime_id"]].copy()
    test_meta = test_meta.rename(columns={source_col: "source_id"})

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
        test_meta=test_meta,
    )


def gate_targets_from_mask(mask_present: torch.Tensor) -> torch.Tensor:
    expert_targets = [
        [0, 1, 2],
        [1, 3, 4, 5],
        [1, 6],
        [1, 7, 8],
    ]
    scores = []
    for indices in expert_targets:
        scores.append(mask_present[:, indices].mean(dim=1))
    scores = torch.stack(scores, dim=1)
    scores = scores / scores.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return scores


def plot_routing(
    routing_by_regime: pd.DataFrame,
    routing_overall: pd.DataFrame,
    out_path: Path,
) -> None:
    regime_table = routing_by_regime[routing_by_regime["fold"] == "all"].copy()
    expert_cols = [c for c in regime_table.columns if c.startswith("expert_")]
    regime_table = regime_table.sort_values("regime_id")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    heat = regime_table[expert_cols].values
    im = axes[0].imshow(heat, aspect="auto", cmap="viridis")
    axes[0].set_xticks(np.arange(len(expert_cols)))
    axes[0].set_xticklabels(expert_cols)
    axes[0].set_yticks(np.arange(len(regime_table)))
    axes[0].set_yticklabels(regime_table["regime_id"].astype(str).values)
    axes[0].set_title("Routing by regime (mean weights)")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    overall = routing_overall[routing_overall["fold"] == "all"].iloc[0]
    axes[1].bar(expert_cols, [overall[c] for c in expert_cols], color="#1f77b4")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Overall expert utilization")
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
    gate_mode = config.get("gate_mode", "learned")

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

    routing_rows = []

    for fold in folds:
        fold_data = build_fold_data(df, assignments, fold)
        normalizer, _, _ = build_normalizer(
            pd.concat([fold_data.X_train, fold_data.y_train], axis=1),
            output_norm,
        )

        mask_present = fold_data.mask_test
        X_test = normalize_inputs(
            fold_data.X_test.values, normalizer, mask_present
        )
        gate_mask = (
            np.zeros((len(mask_present), gate_input_dim), dtype=np.float32)
            if args.gate_mask_mode == "zeros"
            else (1 - mask_present).astype(np.float32)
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
            gate_mask_tensor = torch.tensor(gate_mask, dtype=torch.float32)
            alpha_override = None
            if gate_mode == "mask":
                alpha_override = gate_targets_from_mask(
                    torch.tensor(mask_present, dtype=torch.float32)
                )
            _, alpha_soft = model(
                X_test_tensor,
                mask_test,
                ps_mask,
                gate_mask=gate_mask_tensor,
                alpha_override=alpha_override,
            )
            alpha_soft = alpha_soft.cpu().numpy()

        regime_ids = fold_data.test_meta["regime_id"].values
        source_ids = fold_data.test_meta["source_id"].values
        for idx in range(len(alpha_soft)):
            routing_rows.append(
                {
                    "fold": int(fold),
                    "regime_id": int(regime_ids[idx]),
                    "source_id": source_ids[idx],
                    "expert_0": float(alpha_soft[idx, 0]),
                    "expert_1": float(alpha_soft[idx, 1]),
                    "expert_2": float(alpha_soft[idx, 2]),
                    "expert_3": float(alpha_soft[idx, 3]),
                }
            )

    routing_df = pd.DataFrame(routing_rows)
    expert_cols = [c for c in routing_df.columns if c.startswith("expert_")]

    routing_by_regime = (
        routing_df.groupby(["fold", "regime_id"])[expert_cols]
        .mean()
        .reset_index()
    )
    counts = routing_df.groupby(["fold", "regime_id"]).size().reset_index(name="sample_count")
    routing_by_regime = routing_by_regime.merge(counts, on=["fold", "regime_id"])

    overall_regime = (
        routing_df.groupby("regime_id")[expert_cols]
        .mean()
        .reset_index()
    )
    overall_regime["fold"] = "all"
    counts_all = routing_df.groupby("regime_id").size().reset_index(name="sample_count")
    overall_regime = overall_regime.merge(counts_all, on="regime_id")
    routing_by_regime = pd.concat([routing_by_regime, overall_regime], ignore_index=True)

    routing_by_source = (
        routing_df.groupby(["source_id"])[expert_cols]
        .mean()
        .reset_index()
    )
    routing_by_source["fold"] = routing_df.groupby("source_id")["fold"].first().values
    routing_by_source["sample_count"] = routing_df.groupby("source_id").size().values

    routing_overall = routing_df.groupby("fold")[expert_cols].mean().reset_index()
    overall = routing_df[expert_cols].mean().to_dict()
    routing_overall = pd.concat(
        [routing_overall, pd.DataFrame([{"fold": "all", **overall}])],
        ignore_index=True,
    )

    run_id = run_dir.name.replace("model_weights_", "").replace(f"_{args.split_version}", "")
    routing_by_regime_path = (
        results_dir
        / "tables"
        / f"routing_by_regime_{args.dataset_version}_{args.split_version}_{run_id}.csv"
    )
    routing_by_source_path = (
        results_dir
        / "tables"
        / f"routing_by_source_{args.dataset_version}_{args.split_version}_{run_id}.csv"
    )
    routing_overall_path = (
        results_dir
        / "tables"
        / f"routing_overall_{args.dataset_version}_{args.split_version}_{run_id}.csv"
    )
    routing_by_regime_path.parent.mkdir(parents=True, exist_ok=True)
    routing_by_regime.to_csv(routing_by_regime_path, index=False)
    routing_by_source.to_csv(routing_by_source_path, index=False)
    routing_overall.to_csv(routing_overall_path, index=False)

    fig_path = (
        results_dir
        / "figures"
        / f"fig_expert_routing_{args.dataset_version}_{args.split_version}_{run_id}.pdf"
    )
    plot_routing(routing_by_regime, routing_overall, fig_path)

    print(f"Wrote routing by regime: {routing_by_regime_path}")
    print(f"Wrote routing by source: {routing_by_source_path}")
    print(f"Wrote routing overall: {routing_overall_path}")
    print(f"Wrote routing figure: {fig_path}")


if __name__ == "__main__":
    main()
