#!/usr/bin/env python3
"""Build group and random splits with leakage checks (EXP-03)."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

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
        "--split-version",
        required=True,
        help="Split version label (e.g., split_group_pppyro_v0.2.0_v1).",
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=5,
        help="Number of folds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split shuffling.",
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
        "--splits-dir",
        default="splits",
        help="Base splits directory.",
    )
    return parser.parse_args()


def load_targets(data_dir: Path) -> List[str]:
    target_index = pd.read_csv(data_dir / "dictionaries" / "target_index.csv")
    return target_index["target"].tolist()


def assign_group_folds(
    df: pd.DataFrame, group_col: str, k_folds: int, seed: int
) -> pd.Series:
    groups = df.groupby(group_col).size().reset_index(name="count")
    groups = groups.sort_values("count", ascending=False)

    rng = random.Random(seed)
    group_list = groups[group_col].tolist()
    rng.shuffle(group_list)

    # Re-sort by count after shuffle for deterministic tie-breaking
    groups = groups.set_index(group_col).loc[group_list].reset_index()
    groups = groups.sort_values("count", ascending=False)

    fold_sizes = [0] * k_folds
    group_to_fold: Dict[str, int] = {}
    for _, row in groups.iterrows():
        fold_idx = int(np.argmin(fold_sizes))
        group_to_fold[row[group_col]] = fold_idx
        fold_sizes[fold_idx] += int(row["count"])

    return df[group_col].map(group_to_fold)


def assign_random_folds(df: pd.DataFrame, k_folds: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    folds = np.zeros(len(df), dtype=int)
    for idx, row_idx in enumerate(indices):
        folds[row_idx] = idx % k_folds
    return pd.Series(folds, index=df.index)


def write_fold_assignments(
    df: pd.DataFrame, fold_series: pd.Series, out_path: Path
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assignments = df[["experiment_id", "source_id"]].copy()
    assignments["fold"] = fold_series.astype(int)
    assignments.to_csv(out_path, index=False)


def write_split_metadata(
    out_path: Path,
    dataset_version: str,
    split_version: str,
    split_type: str,
    k_folds: int,
    seed: int,
    group_field: str,
    df: pd.DataFrame,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_version": dataset_version,
        "split_version": split_version,
        "split_type": split_type,
        "k_folds": k_folds,
        "seed": seed,
        "group_field": group_field,
        "num_samples": int(len(df)),
        "num_sources": int(df["source_id"].nunique()),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    out_path.write_text(json.dumps(payload, indent=2))


def compute_leakage(
    df: pd.DataFrame, fold_series: pd.Series, split_type: str
) -> pd.DataFrame:
    rows = []
    for fold in sorted(fold_series.unique()):
        test_mask = fold_series == fold
        train = df.loc[~test_mask]
        test = df.loc[test_mask]

        source_overlap = sorted(set(train["source_id"]) & set(test["source_id"]))
        sig_overlap = sorted(
            set(train["experiment_signature"]) & set(test["experiment_signature"])
        )

        rows.append(
            {
                "split_type": split_type,
                "fold": int(fold),
                "leakage_type": "source_id_overlap",
                "overlap_count": len(source_overlap),
                "overlap_examples": ";".join(source_overlap[:5]),
            }
        )
        rows.append(
            {
                "split_type": split_type,
                "fold": int(fold),
                "leakage_type": "experiment_signature_overlap",
                "overlap_count": len(sig_overlap),
                "overlap_examples": ";".join(sig_overlap[:5]),
            }
        )

    return pd.DataFrame(rows)


def write_split_cards(
    df: pd.DataFrame,
    fold_series: pd.Series,
    targets: List[str],
    split_type: str,
    split_version: str,
    out_path: Path,
) -> None:
    rows = []
    for fold in sorted(fold_series.unique()):
        test_mask = fold_series == fold
        subset = df.loc[test_mask]
        row = {
            "split_version": split_version,
            "split_type": split_type,
            "fold": int(fold),
            "sample_count": int(len(subset)),
            "source_count": int(subset["source_id"].nunique()),
        }
        for target in targets:
            row[f"{target}_non_missing"] = int(subset[target].notna().sum())
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    splits_dir = Path(args.splits_dir)

    dataset_path = data_dir / "processed" / f"{args.dataset_version}.csv"
    df = pd.read_csv(dataset_path)
    targets = load_targets(data_dir)

    # Group split
    group_fold_series = assign_group_folds(
        df, group_col="source_id", k_folds=args.k_folds, seed=args.seed
    )
    group_split_dir = splits_dir / "group_splits" / args.split_version
    group_assignments_path = group_split_dir / "fold_assignments.csv"
    write_fold_assignments(df, group_fold_series, group_assignments_path)

    group_metadata_path = group_split_dir / "split_metadata.json"
    write_split_metadata(
        group_metadata_path,
        args.dataset_version,
        args.split_version,
        "group",
        args.k_folds,
        args.seed,
        "source_id",
        df,
    )

    group_cards_path = results_dir / "tables" / f"split_cards_{args.split_version}.csv"
    write_split_cards(df, group_fold_series, targets, "group", args.split_version, group_cards_path)

    group_leakage = compute_leakage(df, group_fold_series, "group")

    # Random split (secondary)
    random_split_version = args.split_version.replace("group", "random")
    random_fold_series = assign_random_folds(df, args.k_folds, args.seed)
    random_split_dir = splits_dir / "random_splits" / random_split_version
    random_assignments_path = random_split_dir / "fold_assignments.csv"
    write_fold_assignments(df, random_fold_series, random_assignments_path)

    random_metadata_path = random_split_dir / "split_metadata.json"
    write_split_metadata(
        random_metadata_path,
        args.dataset_version,
        random_split_version,
        "random",
        args.k_folds,
        args.seed,
        "row_index",
        df,
    )

    random_cards_path = results_dir / "tables" / f"split_cards_{random_split_version}.csv"
    write_split_cards(df, random_fold_series, targets, "random", random_split_version, random_cards_path)

    random_leakage = compute_leakage(df, random_fold_series, "random")

    leakage_report_path = results_dir / "tables" / f"leakage_report_{args.split_version}.csv"
    leakage_report = pd.concat([group_leakage, random_leakage], ignore_index=True)
    leakage_report.to_csv(leakage_report_path, index=False)

    print(f"Wrote group assignments: {group_assignments_path}")
    print(f"Wrote group metadata: {group_metadata_path}")
    print(f"Wrote group split cards: {group_cards_path}")
    print(f"Wrote random assignments: {random_assignments_path}")
    print(f"Wrote random metadata: {random_metadata_path}")
    print(f"Wrote random split cards: {random_cards_path}")
    print(f"Wrote leakage report: {leakage_report_path}")


if __name__ == "__main__":
    main()
