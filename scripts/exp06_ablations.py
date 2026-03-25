#!/usr/bin/env python3
"""Run EXP-06 ablations for PC-MG-MoE and collect summary artifacts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import subprocess
from typing import List

import pandas as pd
import matplotlib.pyplot as plt


BASE_ARGS = [
    "--epochs",
    "120",
    "--batch-size",
    "32",
    "--patience",
    "15",
    "--encoder-dim",
    "256",
    "--lambda-soft",
    "0.1",
    "--lambda-balance",
    "0.01",
    "--lambda-constraints",
    "0.0",
    "--lambda-gate",
    "0.0",
    "--output-norm",
    "global",
    "--lr",
    "0.001",
    "--weight-decay",
    "0.0001",
    "--gate-temperature",
    "2.0",
    "--expert-activation",
    "linear",
    "--gate-mode",
    "learned",
    "--gate-input-dim",
    "9",
]


@dataclass
class AblationVariant:
    name: str
    extra_args: List[str]
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--split-type", choices=["group", "random"], default="group")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--scripts-dir", default="scripts")
    return parser.parse_args()


def latest_run_dir(results_dir: Path, split_version: str, before: set[str]) -> Path:
    candidates = [
        p for p in results_dir.glob(f"artifacts/model_weights_*_{split_version}")
    ]
    if not candidates:
        raise RuntimeError("No run directories found after ablation run.")
    new_runs = [p for p in candidates if p.name not in before]
    if new_runs:
        return max(new_runs, key=lambda p: p.stat().st_mtime)
    return max(candidates, key=lambda p: p.stat().st_mtime)


def run_variant(
    variant: AblationVariant,
    args: argparse.Namespace,
    results_dir: Path,
) -> dict:
    before = {p.name for p in results_dir.glob(f"artifacts/model_weights_*_{args.split_version}")}
    cmd = [
        "python3",
        str(Path(args.scripts_dir) / "exp05_pcmgmoe.py"),
        "--dataset-version",
        args.dataset_version,
        "--split-version",
        args.split_version,
        "--split-type",
        args.split_type,
        *BASE_ARGS,
        *variant.extra_args,
    ]
    subprocess.run(cmd, check=True)

    run_dir = latest_run_dir(results_dir, args.split_version, before)
    run_id = run_dir.name.replace("model_weights_", "").replace(f"_{args.split_version}", "")

    metrics_dir = results_dir / "metrics"
    summary_src = metrics_dir / f"pcmgmoe_{args.split_type}_{args.dataset_version}_{args.split_version}.csv"
    per_fold_src = metrics_dir / f"pcmgmoe_{args.split_type}_per_fold_{args.dataset_version}_{args.split_version}.csv"
    per_target_src = metrics_dir / f"pcmgmoe_{args.split_type}_per_target_{args.dataset_version}_{args.split_version}.csv"

    summary_dst = metrics_dir / (
        f"pcmgmoe_{args.split_type}_{args.dataset_version}_{args.split_version}_{variant.name}_{run_id}.csv"
    )
    per_fold_dst = metrics_dir / (
        f"pcmgmoe_{args.split_type}_per_fold_{args.dataset_version}_{args.split_version}_{variant.name}_{run_id}.csv"
    )
    per_target_dst = metrics_dir / (
        f"pcmgmoe_{args.split_type}_per_target_{args.dataset_version}_{args.split_version}_{variant.name}_{run_id}.csv"
    )

    summary_dst.write_bytes(summary_src.read_bytes())
    per_fold_dst.write_bytes(per_fold_src.read_bytes())
    per_target_dst.write_bytes(per_target_src.read_bytes())

    summary = pd.read_csv(summary_dst).iloc[0]

    return {
        "variant": variant.name,
        "mse_mean": summary["mse_mean"],
        "mse_std": summary["mse_std"],
        "mae_mean": summary["mae_mean"],
        "mae_std": summary["mae_std"],
        "r2_mean": summary["r2_mean"],
        "r2_std": summary["r2_std"],
        "run_id": run_id,
        "run_dir": str(run_dir),
        "notes": variant.notes,
    }


def plot_ablation_summary(df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["mse_mean", "mae_mean", "r2_mean"]
    labels = ["MSE (↓)", "MAE (↓)", "R² (↑)"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle("EXP-06 Ablation Summary (Group Split)", fontsize=12)

    for idx, (metric, label) in enumerate(zip(metrics, labels)):
        ax = axes[idx]
        values = df[metric].tolist()
        ax.bar(df["variant"], values, color=colors[: len(values)])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)

    variants = [
        AblationVariant("full_pure", [], "Best pure PC-MG-MoE config"),
        AblationVariant("no_mask_gate", ["--gate-mask-mode", "zeros"], "Gate sees zeros"),
        AblationVariant("no_balance", ["--lambda-balance", "0.0"], "Remove load balance loss"),
        AblationVariant("hard_routing", ["--gate-mode", "mask"], "Mask-based routing"),
        AblationVariant("constraints_on", ["--lambda-constraints", "0.02"], "Enable constraints"),
    ]

    rows = []
    for variant in variants:
        rows.append(run_variant(variant, args, results_dir))

    out_path = (
        results_dir
        / "metrics"
        / f"ablations_{args.split_type}_{args.dataset_version}_{args.split_version}.csv"
    )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    fig_path = (
        results_dir
        / "figures"
        / f"fig_ablation_summary_{args.dataset_version}_{args.split_version}.pdf"
    )
    plot_ablation_summary(df, fig_path)

    print(f"Wrote ablation summary: {out_path}")
    print(f"Wrote ablation figure: {fig_path}")


if __name__ == "__main__":
    main()
