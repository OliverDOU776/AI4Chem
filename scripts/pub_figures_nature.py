#!/usr/bin/env python3
"""Generate Nature-style multi-panel figures for paper results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "lines.linewidth": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
    )


def load_baseline_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def load_pcmgmoe_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def load_per_target(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def plot_benchmark_panel(
    ax: plt.Axes,
    baselines: pd.DataFrame,
    pcmgmoe: pd.DataFrame,
) -> None:
    metrics = ["mse_mean", "mae_mean", "r2_mean"]
    labels = ["MSE (down)", "MAE (down)", "R2 (up)"]
    baseline_best = []
    for metric in metrics:
        if metric == "r2_mean":
            baseline_best.append(baselines[metric].max())
        else:
            baseline_best.append(baselines[metric].min())
    pcm_vals = [float(pcmgmoe[m].iloc[0]) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width / 2, baseline_best, width, label="Best baseline", color="#4C78A8")
    ax.bar(x + width / 2, pcm_vals, width, label="PC-MG-MoE (hybrid)", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_title("Aggregate metrics (group split)")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_per_target_panel(
    ax: plt.Axes,
    baselines_per_target: pd.DataFrame,
    pcmgmoe_per_target: pd.DataFrame,
) -> None:
    best_baseline = (
        baselines_per_target.groupby("target")["r2_mean"].max().reset_index()
    )
    pcm = pcmgmoe_per_target[["target", "r2_mean"]].copy()
    merged = best_baseline.merge(pcm, on="target", suffixes=("_baseline", "_pcmgmoe"))
    merged = merged.sort_values("r2_mean_pcmgmoe")

    y = np.arange(len(merged))
    ax.plot(
        merged["r2_mean_baseline"],
        y,
        "o",
        color="#4C78A8",
        label="Best baseline",
        markersize=4,
    )
    ax.plot(
        merged["r2_mean_pcmgmoe"],
        y,
        "o",
        color="#F58518",
        label="PC-MG-MoE",
        markersize=4,
    )
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["target"])
    ax.set_xlabel("R2")
    ax.set_title("Per-target R2 (baseline vs model)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)


def plot_ablation_panel(ax: plt.Axes, ablations: pd.DataFrame) -> None:
    ablations = ablations.copy()
    full = ablations[ablations["variant"] == "full_pure"].iloc[0]
    ablations["delta_r2"] = ablations["r2_mean"] - full["r2_mean"]
    ablations = ablations.sort_values("delta_r2")

    colors = ["#B2B2B2" if v != "full_pure" else "#4C78A8" for v in ablations["variant"]]
    ax.barh(ablations["variant"], ablations["delta_r2"], color=colors)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel("Delta R2 vs full")
    ax.set_title("Ablation impact (R2)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)


def plot_physics_panel(
    ax: plt.Axes, violations: pd.DataFrame
) -> None:
    all_rows = violations[violations["fold"] == "all"].copy()
    table = all_rows.pivot(index="constraint", columns="stage", values="violation_rate")
    constraints = table.index.tolist()
    pre = table["pre"].values
    post = table["post"].values

    x = np.arange(len(constraints))
    width = 0.35
    ax.bar(x - width / 2, pre, width, label="Pre", color="#D65F5F")
    ax.bar(x + width / 2, post, width, label="Post", color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels(constraints, rotation=30, ha="right")
    ax.set_ylabel("Violation rate")
    ax.set_title("Constraint violations (pre/post)")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_distortion_panel(ax: plt.Axes, distortion: pd.DataFrame) -> None:
    dist = distortion[distortion["target"] != "overall"].copy()
    dist = dist.sort_values("mean_abs_diff", ascending=False)
    ax.bar(dist["target"], dist["mean_abs_diff"], color="#7A5195")
    ax.set_xticks(np.arange(len(dist)))
    ax.set_xticklabels(dist["target"], rotation=45, ha="right")
    ax.set_ylabel("Mean abs diff (wt.%)")
    ax.set_title("Projection distortion by target")
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_routing_panel(ax: plt.Axes, routing_by_regime: pd.DataFrame) -> None:
    table = routing_by_regime[routing_by_regime["fold"] == "all"].copy()
    expert_cols = [c for c in table.columns if c.startswith("expert_")]
    table = table.sort_values("regime_id")
    heat = table[expert_cols].values
    im = ax.imshow(heat, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(expert_cols)))
    ax.set_xticklabels(expert_cols)
    ax.set_yticks(np.arange(len(table)))
    ax.set_yticklabels(table["regime_id"].astype(str).values)
    ax.set_title("Routing by regime")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_inverse_panel(ax: plt.Axes, scenario_a: pd.DataFrame, scenario_b: pd.DataFrame) -> None:
    ax.plot(
        np.arange(len(scenario_a)),
        scenario_a["objective"],
        marker="o",
        label="INV-A (Aromatics)",
        color="#4C78A8",
        markersize=3,
    )
    ax.plot(
        np.arange(len(scenario_b)),
        scenario_b["objective"],
        marker="o",
        label="INV-B (Liquid)",
        color="#F58518",
        markersize=3,
    )
    ax.set_xlabel("Top-k rank")
    ax.set_ylabel("Objective (wt.%)")
    ax.set_title("Inverse design top-k")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def main() -> None:
    setup_style()
    out_dir = Path("output/final_pub_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines = load_baseline_summary(
        Path("results/metrics/baselines_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    )
    pcmgmoe = load_pcmgmoe_summary(
        Path("results/metrics/pcmgmoe_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1115.csv")
    )
    baselines_per_target = load_per_target(
        Path("results/metrics/baselines_group_per_target_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    )
    pcmgmoe_per_target = load_per_target(
        Path("results/metrics/pcmgmoe_group_per_target_summary_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1115.csv")
    )
    ablations = pd.read_csv(
        Path("results/metrics/ablations_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    )
    violations = pd.read_csv(
        Path("results/tables/physics_violations_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    )
    distortion = pd.read_csv(
        Path("results/tables/calibration_distortion_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    )
    routing_by_regime = pd.read_csv(
        Path("results/tables/routing_by_regime_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    )
    inv_a = pd.read_csv(
        Path("results/tables/inverse_design_recommendations_INV-A-PS10-Aromatics_pppyro_v0.2.1.csv")
    )
    inv_b = pd.read_csv(
        Path("results/tables/inverse_design_recommendations_INV-B-Liquid-LowGas_pppyro_v0.2.1.csv")
    )

    # Figure 1: benchmarks + ablations
    fig1, axes1 = plt.subplots(2, 2, figsize=(7.2, 6.2))
    plot_benchmark_panel(axes1[0, 0], baselines, pcmgmoe)
    panel_label(axes1[0, 0], "A")
    plot_per_target_panel(axes1[0, 1], baselines_per_target, pcmgmoe_per_target)
    panel_label(axes1[0, 1], "B")
    plot_ablation_panel(axes1[1, 0], ablations)
    panel_label(axes1[1, 0], "C")
    axes1[1, 1].axis("off")
    fig1.tight_layout()
    fig1_path = out_dir / "fig_nature_benchmark_ablation.pdf"
    fig1.savefig(fig1_path)
    fig1.savefig(out_dir / "fig_nature_benchmark_ablation.png")
    plt.close(fig1)

    # Figure 2: physics + routing + inverse design
    fig2, axes2 = plt.subplots(2, 2, figsize=(7.2, 6.2))
    plot_physics_panel(axes2[0, 0], violations)
    panel_label(axes2[0, 0], "D")
    plot_distortion_panel(axes2[0, 1], distortion)
    panel_label(axes2[0, 1], "E")
    plot_routing_panel(axes2[1, 0], routing_by_regime)
    panel_label(axes2[1, 0], "F")
    plot_inverse_panel(axes2[1, 1], inv_a, inv_b)
    panel_label(axes2[1, 1], "G")
    fig2.tight_layout()
    fig2_path = out_dir / "fig_nature_physics_routing_inverse.pdf"
    fig2.savefig(fig2_path)
    fig2.savefig(out_dir / "fig_nature_physics_routing_inverse.png")
    plt.close(fig2)

    print(f"Wrote Nature-style figures to {out_dir}")


if __name__ == "__main__":
    main()
