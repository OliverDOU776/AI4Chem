#!/usr/bin/env python3
"""Build the processed dataset, dictionaries, and accounting artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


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

RAW_INPUT_RENAMES = {"Reaction temperature (℃)": "temperature_c"}

RAW_TARGET_RENAMES = {
    "Liquid": "liquid",
    "Gas": "gas",
    "Solid": "solid",
    "Gasoline range hydrocarbons (C5-C12)": "gasoline_range",
    "Diesel range hydrocarbons (C13-C20)": "diesel_range",
    "Wax (>C21)": "wax",
    "Aromatics": "aromatics",
    "BTX": "btx",
    "Styrene": "styrene",
}


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: int
    targets: List[str]


REGIMES: Dict[str, RegimeSpec] = {
    "sub1": RegimeSpec(1, ["gas", "liquid", "solid"]),
    "sub2": RegimeSpec(2, ["liquid", "gasoline_range", "diesel_range", "wax"]),
    "sub3": RegimeSpec(3, ["liquid", "aromatics"]),
    "sub4": RegimeSpec(4, ["liquid", "btx", "styrene"]),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-version",
        default="pppyro_v0.1.0",
        help="Processed dataset version label.",
    )
    parser.add_argument(
        "--raw-file",
        default=None,
        help="Optional combined raw Excel file to process.",
    )
    parser.add_argument(
        "--raw-id",
        default=f"raw_{date.today().isoformat()}",
        help="Identifier for raw dataset snapshot.",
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
        "--regime-mode",
        choices=["strict", "observed"],
        default="strict",
        help="strict enforces 4 canonical regimes; observed enumerates masks.",
    )
    parser.add_argument(
        "--dedupe-signature",
        action="store_true",
        help="Drop duplicate experiment_signature rows (keep first).",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_catalyst(series: pd.Series) -> pd.Series:
    if series.dtype.kind in "biufc":
        return series.astype(float)

    mapping = {"Yes": 1.0, "No": 0.0}
    unknown = set(series.dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected Catalyst values: {sorted(unknown)}")
    return series.map(mapping).astype(float)


def build_raw_manifest(raw_dir: Path, raw_id: str, out_path: Path) -> None:
    rows = []
    for path in sorted(raw_dir.glob("*.xlsx")):
        rows.append(
            {
                "raw_id": raw_id,
                "file_name": path.name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_mask(row: pd.Series) -> str:
    return ",".join("1" if pd.notna(row[target]) else "0" for target in CANON_TARGETS)


def expected_mask(targets: Iterable[str]) -> str:
    target_set = set(targets)
    return ",".join("1" if name in target_set else "0" for name in CANON_TARGETS)


def format_signature_value(value: float) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.6g}"


def build_experiment_signature(row: pd.Series) -> str:
    parts = [f"{col}={format_signature_value(row[col])}" for col in CANON_INPUTS]
    return "|".join(parts)


def validate_ranges(df: pd.DataFrame) -> None:
    for col in ["PE", "PP", "PS", "PVC", "OTHER"]:
        if df[col].min() < 0 or df[col].max() > 100:
            raise ValueError(f"{col} outside 0-100 range")

    if df["temperature_c"].min() < 0 or df["temperature_c"].max() > 1000:
        raise ValueError("temperature_c outside 0-1000 range")

    if df["catalyst"].dropna().isin([0.0, 1.0]).all() is False:
        raise ValueError("catalyst must be 0 or 1")

    for col in CANON_TARGETS:
        if df[col].dropna().min() < 0 or df[col].dropna().max() > 100:
            raise ValueError(f"{col} outside 0-100 range")

def build_mask_mapping(mask_series: pd.Series, regime_mode: str) -> Dict[str, int]:
    if regime_mode == "strict":
        return {expected_mask(spec.targets): spec.regime_id for spec in REGIMES.values()}

    unique_masks = sorted(mask_series.unique())
    return {mask: idx + 1 for idx, mask in enumerate(unique_masks)}


def dedupe_by_signature(df: pd.DataFrame, enabled: bool) -> pd.DataFrame:
    if not enabled:
        return df

    before = len(df)
    deduped = df.drop_duplicates(subset=["experiment_signature"], keep="first")
    deduped = deduped.reset_index(drop=True)
    deduped["experiment_id"] = [f"exp_{i:06d}" for i in range(len(deduped))]
    after = len(deduped)
    if after < before:
        print(f"Dropped {before - after} duplicate experiment_signature rows")
    return deduped


def build_processed_dataset_from_subdatasets(
    raw_dir: Path, regime_mode: str
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    frames = []

    for name, spec in REGIMES.items():
        path = raw_dir / f"{name}.xlsx"
        df = pd.read_excel(path)
        df = df.rename(columns=RAW_INPUT_RENAMES | RAW_TARGET_RENAMES)
        df["catalyst"] = normalize_catalyst(df["Catalyst"])
        df = df.drop(columns=["Catalyst"])

        df["subdataset"] = name
        df["raw_row_index"] = np.arange(len(df), dtype=int)

        for target in CANON_TARGETS:
            if target not in df.columns:
                df[target] = np.nan

        df["mask_9"] = df.apply(make_mask, axis=1)
        df["experiment_signature"] = df.apply(build_experiment_signature, axis=1)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["source_id"] = combined["subdataset"].astype(str)
    combined["experiment_id"] = [f"exp_{i:06d}" for i in range(len(combined))]

    mask_to_regime = build_mask_mapping(combined["mask_9"], regime_mode)
    combined["regime_id"] = combined["mask_9"].map(mask_to_regime)
    if combined["regime_id"].isna().any():
        bad = combined[combined["regime_id"].isna()]["mask_9"].unique()
        raise ValueError(f"Unexpected mask patterns: {bad}")

    ordered_cols = (
        [
            "experiment_id",
            "source_id",
            "subdataset",
            "raw_row_index",
            "regime_id",
            "mask_9",
            "experiment_signature",
        ]
        + CANON_INPUTS
        + CANON_TARGETS
    )

    combined = combined[ordered_cols]

    validate_ranges(combined)

    if combined["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment_id detected")
    if combined["source_id"].isna().any():
        raise ValueError("source_id contains null values")

    return combined, mask_to_regime


def resolve_liquid_column(df: pd.DataFrame) -> pd.Series:
    liquid_cols = [col for col in ["Liquid", "Liquid.1", "Liquid.2", "Liquid.3"] if col in df.columns]
    if not liquid_cols:
        raise ValueError("No Liquid columns found in combined dataset")

    liquid_values = df[liquid_cols]
    liquid = liquid_values.bfill(axis=1).iloc[:, 0]

    if liquid.isna().any():
        raise ValueError("Liquid values missing after combining liquid columns")

    diffs = []
    for col in liquid_cols:
        overlap = liquid_values[col].dropna()
        if not overlap.empty:
            diffs.append((overlap - liquid.loc[overlap.index]).abs().max())
    if diffs and max(diffs) > 1e-3:
        raise ValueError("Liquid columns disagree beyond tolerance")

    return liquid


def build_processed_dataset_from_combined(
    raw_file: Path, regime_mode: str
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    df = pd.read_excel(raw_file, header=3)
    df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]

    source_col = "Unnamed: 2"
    temp_col = "Reaction temperature (℃)" if "Reaction temperature (℃)" in df.columns else "Unnamed: 8"
    catalyst_col = "Catalyst" if "Catalyst" in df.columns else "Unnamed: 9"

    for col in [source_col, temp_col, catalyst_col]:
        if col not in df.columns:
            raise ValueError(f"Expected column not found: {col}")

    source_series = df[source_col].ffill()
    if source_series.isna().any():
        raise ValueError("source_id contains null values after forward fill")
    df["source_id"] = source_series.astype(str).str.strip()

    df = df.rename(columns={temp_col: "temperature_c"})
    df["catalyst"] = normalize_catalyst(df[catalyst_col])

    df["liquid"] = resolve_liquid_column(df)
    target_renames = {
        raw: canon for raw, canon in RAW_TARGET_RENAMES.items() if raw != "Liquid"
    }
    df = df.rename(columns=target_renames)

    df["raw_row_index"] = np.arange(len(df), dtype=int)

    for target in CANON_TARGETS:
        if target not in df.columns:
            df[target] = np.nan

    df["mask_9"] = df.apply(make_mask, axis=1)
    df["experiment_signature"] = df.apply(build_experiment_signature, axis=1)
    df["experiment_id"] = [f"exp_{i:06d}" for i in range(len(df))]

    mask_to_regime = build_mask_mapping(df["mask_9"], regime_mode)
    df["regime_id"] = df["mask_9"].map(mask_to_regime)
    if df["regime_id"].isna().any():
        bad = df[df["regime_id"].isna()]["mask_9"].unique()
        raise ValueError(f"Unexpected mask patterns: {bad}")

    ordered_cols = (
        [
            "experiment_id",
            "source_id",
            "raw_row_index",
            "regime_id",
            "mask_9",
            "experiment_signature",
        ]
        + CANON_INPUTS
        + CANON_TARGETS
    )

    df = df[ordered_cols]

    validate_ranges(df)

    if df["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment_id detected")
    if df["source_id"].isna().any():
        raise ValueError("source_id contains null values")

    return df, mask_to_regime


def write_target_index(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "index"])
        for idx, name in enumerate(CANON_TARGETS):
            writer.writerow([name, idx])


def write_dataset_accounting(
    df: pd.DataFrame, dataset_version: str, out_path: Path
) -> None:
    rows = []
    rows.append({"section": "summary", "metric": "dataset_version", "value": dataset_version})
    rows.append({"section": "summary", "metric": "num_experiments", "value": len(df)})
    rows.append({"section": "summary", "metric": "num_sources", "value": df["source_id"].nunique()})
    rows.append({"section": "summary", "metric": "num_regimes", "value": df["regime_id"].nunique()})
    rows.append(
        {
            "section": "summary",
            "metric": "num_fully_observed",
            "value": df[CANON_TARGETS].notna().all(axis=1).sum(),
        }
    )

    for regime_id, count in df["regime_id"].value_counts().sort_index().items():
        rows.append({"section": "regime_counts", "metric": f"regime_{regime_id}", "value": count})

    for target in CANON_TARGETS:
        rows.append(
            {
                "section": "target_non_missing",
                "metric": target,
                "value": df[target].notna().sum(),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def write_mask_patterns(
    df: pd.DataFrame, mask_to_regime: Dict[str, int], out_path: Path
) -> None:
    counts = df["mask_9"].value_counts()
    rows = []
    for mask, count in counts.items():
        targets = [name for name, flag in zip(CANON_TARGETS, mask.split(",")) if flag == "1"]
        rows.append(
            {
                "regime_id": mask_to_regime.get(mask, ""),
                "mask_9": mask,
                "count": count,
                "targets_present": ";".join(targets),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["regime_id", "mask_9", "count", "targets_present"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)

    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    dictionaries_dir = data_dir / "dictionaries"

    processed_dir.mkdir(parents=True, exist_ok=True)
    dictionaries_dir.mkdir(parents=True, exist_ok=True)

    raw_manifest_path = raw_dir / "raw_manifest.csv"
    build_raw_manifest(raw_dir, args.raw_id, raw_manifest_path)

    raw_file = Path(args.raw_file) if args.raw_file else None
    if raw_file is None:
        df, mask_to_regime = build_processed_dataset_from_subdatasets(
            raw_dir, args.regime_mode
        )
    else:
        df, mask_to_regime = build_processed_dataset_from_combined(
            raw_file, args.regime_mode
        )

    df = dedupe_by_signature(df, args.dedupe_signature)

    processed_path = processed_dir / f"{args.dataset_version}.csv"
    df.to_csv(processed_path, index=False)

    target_index_path = dictionaries_dir / "target_index.csv"
    write_target_index(target_index_path)

    accounting_path = results_dir / "tables" / f"dataset_accounting_{args.dataset_version}.csv"
    write_dataset_accounting(df, args.dataset_version, accounting_path)

    mask_pattern_path = results_dir / "tables" / f"mask_patterns_{args.dataset_version}.csv"
    write_mask_patterns(df, mask_to_regime, mask_pattern_path)

    print(f"Wrote processed dataset: {processed_path}")
    print(f"Wrote raw manifest: {raw_manifest_path}")
    print(f"Wrote target index: {target_index_path}")
    print(f"Wrote dataset accounting: {accounting_path}")
    print(f"Wrote mask patterns: {mask_pattern_path}")


if __name__ == "__main__":
    main()
