#!/usr/bin/env python3
"""Run EXP-09 inverse design scenarios with PC-MG-MoE ensemble predictions."""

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


@dataclass
class FoldModel:
    model: ChemMoE
    normalizer: DataNormalizer
    output_min: np.ndarray
    output_max: np.ndarray
    gate_input_dim: int


@dataclass
class Scenario:
    scenario_id: str
    objective: str
    objective_target: str
    temp_range: Tuple[float, float]
    catalyst: int
    polymer_bounds: Dict[str, Tuple[float, float]]
    output_constraints: List[Tuple[str, str, float]]
    candidate_count: int
    top_k: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--split-type", choices=["group", "random"], default="group")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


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


def build_fold_models(
    df: pd.DataFrame,
    assignments: pd.DataFrame,
    run_dir: Path,
    output_norm: str,
    encoder_dim: int,
    gate_input_dim: int,
    gate_temperature: float,
    expert_activation: str,
) -> List[FoldModel]:
    fold_models = []
    folds = sorted(assignments["fold"].unique())
    for fold in folds:
        merged = df.merge(assignments, on="experiment_id", how="inner")
        train = merged[merged["fold"] != fold].copy()

        normalizer, output_min, output_max = build_normalizer(
            pd.concat([train[CANON_INPUTS], train[MODEL_TARGETS]], axis=1),
            output_norm,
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

        fold_models.append(
            FoldModel(
                model=model,
                normalizer=normalizer,
                output_min=output_min,
                output_max=output_max,
                gate_input_dim=gate_input_dim,
            )
        )
    return fold_models


def sample_compositions(
    n_samples: int,
    bounds: Dict[str, Tuple[float, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    samples = []
    attempts = 0
    max_attempts = n_samples * 50
    while len(samples) < n_samples and attempts < max_attempts:
        vec = rng.dirichlet(np.ones(5)) * 100.0
        attempts += 1
        valid = True
        for idx, polymer in enumerate(["PE", "PP", "PS", "PVC", "OTHER"]):
            min_v, max_v = bounds.get(polymer, (0.0, 100.0))
            if vec[idx] < min_v or vec[idx] > max_v:
                valid = False
                break
        if valid:
            samples.append(vec)
    if len(samples) < n_samples:
        raise RuntimeError("Unable to sample enough compositions for constraints.")
    return np.vstack(samples)


def generate_candidates(scenario: Scenario, rng: np.random.Generator) -> pd.DataFrame:
    comps = sample_compositions(scenario.candidate_count, scenario.polymer_bounds, rng)
    temps = rng.uniform(scenario.temp_range[0], scenario.temp_range[1], size=len(comps))
    catalyst = np.full(len(comps), scenario.catalyst, dtype=np.float32)
    data = np.column_stack([comps, temps, catalyst])
    candidates = pd.DataFrame(data, columns=CANON_INPUTS)
    return candidates


def predict_ensemble(
    candidates: pd.DataFrame,
    fold_models: List[FoldModel],
    batch_size: int,
) -> pd.DataFrame:
    preds_all = []
    mask_present = np.ones((len(candidates), MASK_DIM), dtype=np.float32)
    for fold_model in fold_models:
        X = normalize_inputs(
            candidates[CANON_INPUTS].values,
            fold_model.normalizer,
            mask_present,
        )
        gate_mask = np.zeros((len(candidates), fold_model.gate_input_dim), dtype=np.float32)
        preds = []
        for start in range(0, len(candidates), batch_size):
            end = start + batch_size
            X_batch = torch.tensor(X[start:end], dtype=torch.float32)
            mask_batch = torch.isnan(X_batch).float()
            ps_mask = X_batch[:, 2] > 0
            gate_mask_batch = torch.tensor(gate_mask[start:end], dtype=torch.float32)
            with torch.no_grad():
                preds_norm, _ = fold_model.model(
                    X_batch,
                    mask_batch,
                    ps_mask,
                    gate_mask=gate_mask_batch,
                )
            preds_norm = preds_norm.cpu().numpy()
            preds_norm = project_chem(torch.tensor(preds_norm), fold_model.model.col_idx).cpu().numpy()
            preds_batch = preds_norm * (fold_model.output_max - fold_model.output_min) + fold_model.output_min
            preds.append(preds_batch)
        preds_fold = np.vstack(preds)
        preds_all.append(preds_fold)
    preds_mean = np.mean(np.stack(preds_all, axis=0), axis=0)
    pred_df = pd.DataFrame(preds_mean, columns=[MODEL_TO_CANON[t] for t in MODEL_TARGETS])
    return pred_df


def apply_output_constraints(
    preds: pd.DataFrame, constraints: List[Tuple[str, str, float]]
) -> pd.Series:
    feasible = pd.Series(True, index=preds.index)
    for target, op, value in constraints:
        if op == "<=":
            feasible &= preds[target] <= value
        elif op == ">=":
            feasible &= preds[target] >= value
        else:
            raise ValueError(f"Unsupported operator: {op}")
    return feasible


def build_sensitivity(
    top_df: pd.DataFrame, scenario: Scenario, fold_models: List[FoldModel], batch_size: int
) -> pd.DataFrame:
    rows = []
    for idx, row in top_df.iterrows():
        base = row[CANON_INPUTS].to_dict()
        for temp_delta in [-10, 10]:
            pert = base.copy()
            pert["temperature_c"] = float(np.clip(
                pert["temperature_c"] + temp_delta, scenario.temp_range[0], scenario.temp_range[1]
            ))
            rows.append({"scenario_id": scenario.scenario_id, "perturb": f"temp_{temp_delta}", **pert})
        for ps_delta in [-2, 2]:
            pert = base.copy()
            pert["PS"] = max(0.0, pert["PS"] + ps_delta)
            pert["OTHER"] = max(0.0, pert["OTHER"] - ps_delta)
            if pert["OTHER"] >= 0.0:
                rows.append({"scenario_id": scenario.scenario_id, "perturb": f"ps_{ps_delta}", **pert})

    if not rows:
        return pd.DataFrame()

    candidates = pd.DataFrame(rows)
    preds = predict_ensemble(candidates[CANON_INPUTS], fold_models, batch_size)
    combined = pd.concat([candidates.reset_index(drop=True), preds], axis=1)
    combined["objective"] = combined[scenario.objective_target]
    combined["feasible"] = apply_output_constraints(preds, scenario.output_constraints)
    return combined


def plot_scenario(top_df: pd.DataFrame, scenario: Scenario, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(np.arange(len(top_df)), top_df["objective"], color="#1f77b4")
    ax.set_xlabel("Candidate rank")
    ax.set_ylabel(f"{scenario.objective_target} (wt.%)")
    ax.set_title(f"{scenario.scenario_id}: {scenario.objective}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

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

    fold_models = build_fold_models(
        df,
        assignments,
        run_dir,
        output_norm,
        encoder_dim,
        gate_input_dim,
        gate_temperature,
        expert_activation,
    )

    scenarios = [
        Scenario(
            scenario_id="INV-A-PS10-Aromatics",
            objective="Maximize aromatics under low-PS feed",
            objective_target="aromatics",
            temp_range=(400.0, 520.0),
            catalyst=1,
            polymer_bounds={"PS": (0.0, 10.0), "PVC": (0.0, 5.0)},
            output_constraints=[],
            candidate_count=5000,
            top_k=10,
        ),
        Scenario(
            scenario_id="INV-B-Liquid-LowGas",
            objective="Maximize liquid with gas <= 20 wt.%",
            objective_target="liquid",
            temp_range=(450.0, 600.0),
            catalyst=1,
            polymer_bounds={"PS": (0.0, 20.0), "PVC": (0.0, 5.0)},
            output_constraints=[("gas", "<=", 20.0)],
            candidate_count=5000,
            top_k=10,
        ),
    ]

    for scenario in scenarios:
        candidates = generate_candidates(scenario, rng)
        preds = predict_ensemble(candidates, fold_models, args.batch_size)
        combined = pd.concat([candidates.reset_index(drop=True), preds], axis=1)
        combined["objective"] = combined[scenario.objective_target]
        combined["feasible"] = apply_output_constraints(preds, scenario.output_constraints)

        feasible = combined[combined["feasible"]].copy()
        if feasible.empty:
            feasible = combined.copy()
            feasible["feasible"] = False

        top_df = feasible.sort_values("objective", ascending=False).head(scenario.top_k)
        out_path = (
            results_dir
            / "tables"
            / f"inverse_design_recommendations_{scenario.scenario_id}_{args.dataset_version}.csv"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        top_df.to_csv(out_path, index=False)

        sensitivity = build_sensitivity(top_df.head(3), scenario, fold_models, args.batch_size)
        sens_path = (
            results_dir
            / "tables"
            / f"inverse_design_sensitivity_{scenario.scenario_id}_{args.dataset_version}.csv"
        )
        sensitivity.to_csv(sens_path, index=False)

        fig_path = (
            results_dir
            / "figures"
            / f"fig_inverse_design_{scenario.scenario_id}_{args.dataset_version}.pdf"
        )
        plot_scenario(top_df, scenario, fig_path)

        print(f"Wrote recommendations: {out_path}")
        print(f"Wrote sensitivity: {sens_path}")
        print(f"Wrote figure: {fig_path}")


if __name__ == "__main__":
    main()
