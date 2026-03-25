#!/usr/bin/env python3
"""Generate missingness characterization artifacts for EXP-02."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-version",
        required=True,
        help="Processed dataset version label (e.g., pppyro_v0.2.0).",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Base data directory.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Base results directory.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=300,
        help="Max rows to plot in missingness heatmap.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for row sampling.",
    )
    return parser.parse_args()


def load_targets(target_index_path: Path) -> List[str]:
    target_index = pd.read_csv(target_index_path)
    return target_index["target"].tolist()


def validate_against_accounting(
    df: pd.DataFrame, targets: List[str], accounting_path: Path
) -> None:
    accounting = pd.read_csv(accounting_path)
    acct = {(row.section, row.metric): row.value for row in accounting.itertuples(index=False)}

    expected = int(acct[("summary", "num_experiments")])
    if expected != len(df):
        raise ValueError("Accounting num_experiments mismatch")

    for target in targets:
        key = ("target_non_missing", target)
        if key in acct:
            expected_count = int(acct[key])
            actual_count = int(df[target].notna().sum())
            if expected_count != actual_count:
                raise ValueError(f"Accounting mismatch for {target}")


def write_missingness_summary(
    df: pd.DataFrame, targets: List[str], out_path: Path
) -> pd.DataFrame:
    rows = []
    for target in targets:
        non_missing = int(df[target].notna().sum())
        missing_pct = 100.0 * (1.0 - non_missing / len(df))
        rows.append(
            {
                "target": target,
                "non_missing_count": non_missing,
                "missing_percent": round(missing_pct, 2),
            }
        )

    summary = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    return summary


def write_missingness_by_regime(
    df: pd.DataFrame, targets: List[str], out_path: Path
) -> None:
    rows = []
    for regime_id, subset in df.groupby("regime_id"):
        for target in targets:
            non_missing = int(subset[target].notna().sum())
            missing_pct = 100.0 * (1.0 - non_missing / len(subset))
            rows.append(
                {
                    "regime_id": int(regime_id),
                    "target": target,
                    "non_missing_count": non_missing,
                    "missing_percent": round(missing_pct, 2),
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def write_completeness_summary(
    df: pd.DataFrame, targets: List[str], out_path: Path
) -> pd.DataFrame:
    observed_counts = df[targets].notna().sum(axis=1)
    summary = observed_counts.value_counts().sort_index().reset_index()
    summary.columns = ["observed_targets", "sample_count"]
    summary["sample_percent"] = (summary["sample_count"] / len(df) * 100.0).round(2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    return summary


def write_retention_strategies(
    df: pd.DataFrame, targets: List[str], out_path: Path
) -> None:
    missing_pct = df[targets].isna().mean() * 100.0

    rows = []
    complete_case = int(df[targets].notna().all(axis=1).sum())
    rows.append(
        {
            "strategy": "A_complete_case",
            "threshold": "n/a",
            "retained_targets": len(targets),
            "retained_samples": complete_case,
        }
    )

    for threshold in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]:
        kept_targets = missing_pct[missing_pct <= threshold].index.tolist()
        rows.append(
            {
                "strategy": "B_drop_targets",
                "threshold": threshold,
                "retained_targets": len(kept_targets),
                "retained_samples": len(df),
            }
        )

    rows.append(
        {
            "strategy": "C_impute_all",
            "threshold": "n/a",
            "retained_targets": len(targets),
            "retained_samples": len(df),
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def plot_missingness(
    df: pd.DataFrame,
    targets: List[str],
    summary: pd.DataFrame,
    completeness: pd.DataFrame,
    out_path: Path,
    max_rows: int,
    random_state: int,
) -> None:
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 2, 1])

    ax_bar = fig.add_subplot(gs[0, 0])
    ax_bar.barh(summary["target"], summary["missing_percent"], color="#d95f02")
    ax_bar.invert_yaxis()
    ax_bar.set_title("Missing Values by Target (%)")
    ax_bar.set_xlabel("Missing (%)")
    ax_bar.set_ylabel("")
    ax_bar.grid(axis="x", linestyle="--", linewidth=0.5)

    ax_heat = fig.add_subplot(gs[1, 0])
    mask = df[targets].isna()
    if len(mask) > max_rows:
        mask = mask.sample(max_rows, random_state=random_state)
    ax_heat.imshow(mask.T, aspect="auto", interpolation="none", cmap="binary")
    ax_heat.set_yticks(np.arange(len(targets)))
    ax_heat.set_yticklabels(targets, fontsize=8)
    ax_heat.set_xticks([])
    ax_heat.set_title("Missingness Pattern (sampled rows)")

    ax_comp = fig.add_subplot(gs[2, 0])
    ax_comp.bar(completeness["observed_targets"], completeness["sample_percent"], color="#1b9e77")
    ax_comp.set_title("Observed Target Count per Sample")
    ax_comp.set_xlabel("# Observed Targets")
    ax_comp.set_ylabel("Samples (%)")
    ax_comp.grid(axis="y", linestyle="--", linewidth=0.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)

    dataset_path = data_dir / "processed" / f"{args.dataset_version}.csv"
    target_index_path = data_dir / "dictionaries" / "target_index.csv"
    accounting_path = results_dir / "tables" / f"dataset_accounting_{args.dataset_version}.csv"

    df = pd.read_csv(dataset_path)
    targets = load_targets(target_index_path)

    validate_against_accounting(df, targets, accounting_path)

    missingness_path = results_dir / "tables" / f"missingness_summary_{args.dataset_version}.csv"
    missingness_by_regime_path = (
        results_dir / "tables" / f"missingness_by_regime_{args.dataset_version}.csv"
    )
    completeness_path = results_dir / "tables" / f"completeness_summary_{args.dataset_version}.csv"
    retention_path = results_dir / "tables" / f"retention_strategies_{args.dataset_version}.csv"
    figure_path = results_dir / "figures" / f"fig_missingness_{args.dataset_version}.pdf"

    summary = write_missingness_summary(df, targets, missingness_path)
    write_missingness_by_regime(df, targets, missingness_by_regime_path)
    completeness = write_completeness_summary(df, targets, completeness_path)
    write_retention_strategies(df, targets, retention_path)

    plot_missingness(
        df,
        targets,
        summary,
        completeness,
        figure_path,
        args.max_rows,
        args.random_state,
    )

    print(f"Wrote missingness summary: {missingness_path}")
    print(f"Wrote missingness by regime: {missingness_by_regime_path}")
    print(f"Wrote completeness summary: {completeness_path}")
    print(f"Wrote retention strategies: {retention_path}")
    print(f"Wrote missingness figure: {figure_path}")


if __name__ == "__main__":
    main()
