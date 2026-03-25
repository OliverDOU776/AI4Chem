#!/usr/bin/env python3
"""Generate EXP-05 summary artifacts: main performance figure + per-target table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--run-id",
        required=True,
        help="Run ID suffix for PC-MG-MoE metrics (e.g., 20260119-1115).",
    )
    parser.add_argument(
        "--pcmgmoe-summary",
        default="",
        help="Optional override path to PC-MG-MoE summary CSV.",
    )
    parser.add_argument(
        "--pcmgmoe-per-target",
        default="",
        help="Optional override path to PC-MG-MoE per-target CSV.",
    )
    return parser.parse_args()


def load_metrics(results_dir: Path, dataset: str, split: str, run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_path = results_dir / "metrics" / f"baselines_group_{dataset}_{split}.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline summary: {baseline_path}")

    pcmgmoe_summary = (
        results_dir
        / "metrics"
        / f"pcmgmoe_group_{dataset}_{split}_{run_id}.csv"
    )
    pcmgmoe_per_target = (
        results_dir
        / "metrics"
        / f"pcmgmoe_group_per_target_{dataset}_{split}_{run_id}.csv"
    )

    return pd.read_csv(baseline_path), pd.read_csv(pcmgmoe_summary), pd.read_csv(pcmgmoe_per_target)


def write_per_target_summary(per_target: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    summary = (
        per_target.groupby("target")[["mse", "mae", "r2"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["target", "mse_mean", "mse_std", "mae_mean", "mae_std", "r2_mean", "r2_std"]
    summary.to_csv(out_path, index=False)
    return summary


def plot_main_performance(
    baselines: pd.DataFrame,
    pcmgmoe: pd.DataFrame,
    out_path: Path,
    title: str,
) -> None:
    metrics = ["mse_mean", "mae_mean", "r2_mean"]
    labels = ["MSE (↓)", "MAE (↓)", "R² (↑)"]

    baseline_models = baselines["model"].tolist()
    pcmgmoe_label = "PC-MG-MoE (hybrid)"
    models = baseline_models + [pcmgmoe_label]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle(title, fontsize=12)

    for idx, (metric, label) in enumerate(zip(metrics, labels)):
        values = baselines[metric].tolist() + [float(pcmgmoe[metric].iloc[0])]
        ax = axes[idx]
        ax.bar(models, values, color=["#7aa6c2"] * len(baseline_models) + ["#e67e22"])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=50)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)

    baselines, pcmgmoe_summary, pcmgmoe_per_target = load_metrics(
        results_dir, args.dataset_version, args.split_version, args.run_id
    )

    per_target_out = (
        results_dir
        / "metrics"
        / f"pcmgmoe_group_per_target_summary_{args.dataset_version}_{args.split_version}_{args.run_id}.csv"
    )
    write_per_target_summary(pcmgmoe_per_target, per_target_out)

    fig_out = (
        results_dir
        / "figures"
        / f"fig_main_performance_group_{args.dataset_version}_{args.split_version}_{args.run_id}.pdf"
    )
    title = f"Group Split Performance ({args.dataset_version}, {args.split_version})"
    plot_main_performance(baselines, pcmgmoe_summary, fig_out, title)

    print(f"Wrote per-target summary: {per_target_out}")
    print(f"Wrote main performance figure: {fig_out}")


if __name__ == "__main__":
    main()
