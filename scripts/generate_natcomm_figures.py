#!/usr/bin/env python3
"""
Generate Nature Communications publication-quality figures for the PC-MG-MoE paper.

All data is read from results/metrics/ and results/tables/ CSV files.
Output goes to output/natcomm_figures/.
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker

# ──────────────────────────────────────────────────────────
# Style setup — Nature Communications guidelines
# ──────────────────────────────────────────────────────────
SINGLE_COL = 88 / 25.4   # 88 mm → inches
DOUBLE_COL = 180 / 25.4  # 180 mm → inches

# Colorblind-friendly palette (Wong 2011 + adjustments)
C_OURS      = "#E64B35"   # vermillion — our model
C_BASELINE1 = "#4DBBD5"   # cyan — best baseline (RF)
C_BASELINE2 = "#00A087"   # teal — Gradient Boosting
C_BASELINE3 = "#3C5488"   # dark blue — MLP
C_BASELINE4 = "#F39B7F"   # salmon — Ridge
C_BASELINE5 = "#8491B4"   # slate — SVR
C_BASELINE6 = "#7E6148"   # brown — MLP masked
C_PRE       = "#D65F5F"   # red for pre-projection
C_POST      = "#4C78A8"   # blue for post-projection
C_GRAY      = "#999999"

BASELINE_COLORS = {
    "Random Forest":    C_BASELINE1,
    "Gradient Boosting": C_BASELINE2,
    "MLP (imputation)": C_BASELINE3,
    "Ridge":            C_BASELINE4,
    "SVR":              C_BASELINE5,
    "MLP (masked loss)": C_BASELINE6,
    "XGBoost":          "#91D1C2",
    "CatBoost":         "#B09C85",
    "PC-MG-MoE":       C_OURS,
}

TARGET_DISPLAY = {
    "gas": "Gas", "liquid": "Liquid", "solid": "Solid",
    "gasoline_range": "Gasoline", "diesel_range": "Diesel",
    "wax": "Wax", "aromatics": "Aromatics", "btx": "BTX", "styrene": "Styrene",
}

def setup_nature_style():
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.3,
        "patch.linewidth": 0.5,
    })

def panel_label(ax, label, x=-0.15, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left")

# ──────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────
ROOT = Path("/home/developer/Developers/zijia/2025/AI4Chem")
METRICS = ROOT / "results" / "metrics"
TABLES = ROOT / "results" / "tables"
ABLATION_JSON = ROOT / "figures" / "ablations" / "ablation_metrics.json"
OUT_DIR = ROOT / "output" / "natcomm_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_all_data():
    data = {}
    # Baselines (group split)
    data["baselines"] = pd.read_csv(
        METRICS / "baselines_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    data["baselines_per_target"] = pd.read_csv(
        METRICS / "baselines_group_per_target_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    # PC-MG-MoE (group split)
    data["pcmgmoe"] = pd.read_csv(
        METRICS / "pcmgmoe_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1115.csv")
    data["pcmgmoe_per_target"] = pd.read_csv(
        METRICS / "pcmgmoe_group_per_target_summary_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1115.csv")
    # Ablations (group split)
    data["ablations"] = pd.read_csv(
        METRICS / "ablations_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv")
    # Ablation JSON (3-fold CV — Single vs MoE)
    with open(ABLATION_JSON) as f:
        data["ablation_json"] = json.load(f)
    # Physics
    data["violations"] = pd.read_csv(
        TABLES / "physics_violations_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    data["distortion"] = pd.read_csv(
        TABLES / "calibration_distortion_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    # Routing
    data["routing_regime"] = pd.read_csv(
        TABLES / "routing_by_regime_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    data["routing_overall"] = pd.read_csv(
        TABLES / "routing_overall_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1_20260119-1127.csv")
    # Inverse design
    data["inv_a"] = pd.read_csv(
        TABLES / "inverse_design_recommendations_INV-A-PS10-Aromatics_pppyro_v0.2.1.csv")
    data["inv_b"] = pd.read_csv(
        TABLES / "inverse_design_recommendations_INV-B-Liquid-LowGas_pppyro_v0.2.1.csv")
    data["inv_a_sens"] = pd.read_csv(
        TABLES / "inverse_design_sensitivity_INV-A-PS10-Aromatics_pppyro_v0.2.1.csv")
    data["inv_b_sens"] = pd.read_csv(
        TABLES / "inverse_design_sensitivity_INV-B-Liquid-LowGas_pppyro_v0.2.1.csv")
    # Missingness
    data["missingness"] = pd.read_csv(
        TABLES / "missingness_summary_pppyro_v0.2.1.csv")
    data["dataset_accounting"] = pd.read_csv(
        TABLES / "dataset_accounting_pppyro_v0.2.1.csv")
    # Retention strategies
    data["retention"] = pd.read_csv(
        TABLES / "retention_strategies_pppyro_v0.2.1.csv")
    return data


# ══════════════════════════════════════════════════════════
# FIGURE 3: Main Baseline Comparison
# ══════════════════════════════════════════════════════════
def figure3_baseline_comparison(data):
    """
    Three panels:
    (a) MAE bar chart with error bars across all models (incl. XGBoost/CatBoost)
    (b) R² bar chart (separate panel)
    (c) Per-target R² dot plot comparing PC-MG-MoE vs Random Forest (single fair baseline)
    """
    baselines = data["baselines"].copy()
    pcmgmoe = data["pcmgmoe"].copy()
    bl_pt = data["baselines_per_target"].copy()
    pc_pt = data["pcmgmoe_per_target"].copy()

    # Load additional baselines if available
    add_bl_path = METRICS / "additional_baselines_group_pppyro_v0.2.1_split_group_pppyro_v0.2.1_v1.csv"
    if add_bl_path.exists():
        add_bl = pd.read_csv(add_bl_path)
        baselines = pd.concat([baselines, add_bl], ignore_index=True)

    # Combine all models
    pcmgmoe["model"] = "PC-MG-MoE"
    all_models = pd.concat([baselines, pcmgmoe], ignore_index=True)

    # Order: Ours first, then by MAE ascending
    model_order = ["PC-MG-MoE", "Random Forest", "CatBoost", "Gradient Boosting",
                   "MLP (masked loss)", "SVR", "Ridge", "XGBoost", "MLP (imputation)"]
    model_order = [m for m in model_order if m in all_models["model"].values]

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.4)
    ax_mae = fig.add_subplot(gs[0])
    ax_r2 = fig.add_subplot(gs[1])
    ax_pt = fig.add_subplot(gs[2])

    # Panel (a): MAE
    y_pos = np.arange(len(model_order))
    mae_vals = []
    mae_errs = []
    colors_a = []
    for m in model_order:
        row = all_models[all_models["model"] == m].iloc[0]
        mae_vals.append(row["mae_mean"])
        mae_errs.append(row["mae_std"])
        colors_a.append(BASELINE_COLORS.get(m, C_GRAY))

    ax_mae.barh(y_pos, mae_vals, xerr=mae_errs, height=0.6,
                color=colors_a, edgecolor="white", linewidth=0.5,
                capsize=2, error_kw={"linewidth": 0.6})
    ax_mae.set_yticks(y_pos)
    ax_mae.set_yticklabels(model_order, fontsize=6)
    ax_mae.set_xlabel("MAE (wt.%)")
    ax_mae.invert_yaxis()
    ax_mae.set_xlim(0, max(mae_vals) * 1.25)
    for i, (v, e) in enumerate(zip(mae_vals, mae_errs)):
        ax_mae.text(v + e + 0.3, i, f"{v:.1f}", va="center", fontsize=5.5)
    panel_label(ax_mae, "a")

    # Panel (b): R²
    r2_vals = []
    r2_errs = []
    colors_b = []
    for m in model_order:
        row = all_models[all_models["model"] == m].iloc[0]
        r2_vals.append(row["r2_mean"])
        r2_errs.append(row["r2_std"])
        colors_b.append(BASELINE_COLORS.get(m, C_GRAY))

    ax_r2.barh(y_pos, r2_vals, xerr=r2_errs, height=0.6,
               color=colors_b, edgecolor="white", linewidth=0.5,
               capsize=2, error_kw={"linewidth": 0.6})
    ax_r2.set_yticks(y_pos)
    ax_r2.set_yticklabels([], fontsize=6)
    ax_r2.set_xlabel("R²")
    ax_r2.invert_yaxis()
    ax_r2.axvline(0, color=C_GRAY, linewidth=0.6, linestyle="--", zorder=0)
    for i, (v, e) in enumerate(zip(r2_vals, r2_errs)):
        offset = 0.08
        ax_r2.text(v + offset, i, f"{v:.2f}", va="center", ha="left", fontsize=5.5)
    panel_label(ax_r2, "b")

    # Panel (c): Per-target R² dot plot — compare vs RF only (fair single-model comparison)
    rf_pt = bl_pt[bl_pt["model"] == "Random Forest"][["target", "r2_mean"]].copy()
    rf_pt.columns = ["target", "r2_rf"]
    pc_r2 = pc_pt[["target", "r2_mean"]].copy()
    pc_r2.columns = ["target", "r2_ours"]
    merged = rf_pt.merge(pc_r2, on="target")
    merged["display"] = merged["target"].map(TARGET_DISPLAY)
    merged["delta"] = merged["r2_ours"] - merged["r2_rf"]
    merged = merged.sort_values("delta", ascending=True)

    y2 = np.arange(len(merged))
    # Colored connecting lines: green if ours better, red if worse
    for i, row in enumerate(merged.itertuples()):
        color = "#4CAF50" if row.delta >= 0 else "#FF5722"
        ax_pt.plot([row.r2_rf, row.r2_ours], [i, i],
                   color=color, linewidth=1.2, zorder=1, alpha=0.6)
    ax_pt.scatter(merged["r2_rf"], y2, c=C_BASELINE1, s=30,
                  label="Random Forest", zorder=2, edgecolors="white", linewidth=0.4)
    ax_pt.scatter(merged["r2_ours"], y2, c=C_OURS, s=30,
                  label="PC-MG-MoE", zorder=2, edgecolors="white", linewidth=0.4)
    ax_pt.axvline(0, color=C_GRAY, linewidth=0.6, linestyle="--", zorder=0)
    ax_pt.set_yticks(y2)
    ax_pt.set_yticklabels(merged["display"])
    ax_pt.set_xlabel("R²")
    ax_pt.invert_yaxis()
    ax_pt.legend(loc="lower right", markerscale=0.8, fontsize=6)
    # Add win count
    wins = (merged["delta"] >= 0).sum()
    ax_pt.text(0.02, 0.02, f"PC-MG-MoE better:\n{wins}/{len(merged)} targets",
               transform=ax_pt.transAxes, fontsize=5.5, va="bottom",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9",
                         edgecolor="#4CAF50", linewidth=0.5, alpha=0.9))
    panel_label(ax_pt, "c")

    fig.savefig(OUT_DIR / "fig3_baseline_comparison.pdf")
    fig.savefig(OUT_DIR / "fig3_baseline_comparison.png")
    plt.close(fig)
    print("  Figure 3: Baseline comparison done.")


# ══════════════════════════════════════════════════════════
# FIGURE 4: Ablation Studies
# ══════════════════════════════════════════════════════════
def figure4_ablation_studies(data):
    """
    Four panels:
    (a) Single vs MoE validation learning curves (from ablation_json)
    (b) Aggregate ablation bar chart (delta R² vs full model on group split)
    (c) Pre/post physics violation rates
    (d) Calibration distortion by target
    """
    abl_json = data["ablation_json"]
    ablations = data["ablations"].copy()
    violations = data["violations"].copy()
    distortion = data["distortion"].copy()

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.72))
    gs = gridspec.GridSpec(2, 2, hspace=0.5, wspace=0.4)

    # Panel (a): Per-output R² comparison (Single vs MoE)
    ax_a = fig.add_subplot(gs[0, 0])
    svm = abl_json["single_vs_moe"]
    s_folds = svm["single"]["folds"]
    m_folds = svm["moe"]["folds"]

    # Collect per-output R² across folds
    output_names = list(s_folds[0]["per_output"].keys())
    short_names = {
        "Liquid": "Liquid", "Gas": "Gas", "Solid": "Solid",
        "Gasoline range hydrocarbons (C5-C12)": "Gasoline",
        "Diesel range hydrocarbons (C13-C20)": "Diesel",
        "Wax (>C21)": "Wax", "Aromatics": "Aromatics",
        "BTX": "BTX", "Styrene": "Styrene",
    }

    s_r2_avg = {}
    m_r2_avg = {}
    for name in output_names:
        s_vals = [f["per_output"][name]["r2"] for f in s_folds]
        m_vals = [f["per_output"][name]["r2"] for f in m_folds]
        s_r2_avg[name] = np.mean(s_vals)
        m_r2_avg[name] = np.mean(m_vals)

    # Sort by delta R²
    deltas = {n: m_r2_avg[n] - s_r2_avg[n] for n in output_names}
    sorted_names = sorted(output_names, key=lambda n: deltas[n])
    y = np.arange(len(sorted_names))
    width = 0.35

    s_vals_sorted = [s_r2_avg[n] for n in sorted_names]
    m_vals_sorted = [m_r2_avg[n] for n in sorted_names]
    labels_sorted = [short_names.get(n, n) for n in sorted_names]

    ax_a.barh(y - width/2, s_vals_sorted, width, label="Single expert",
              color=C_BASELINE1, edgecolor="white", linewidth=0.3)
    ax_a.barh(y + width/2, m_vals_sorted, width, label="MoE (ours)",
              color=C_OURS, edgecolor="white", linewidth=0.3)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels_sorted, fontsize=6)
    ax_a.set_xlabel("R²")
    ax_a.axvline(0, color=C_GRAY, linewidth=0.6, linestyle="--")
    ax_a.legend(loc="lower right", fontsize=6)
    ax_a.grid(axis="x", alpha=0.3)

    # Add summary box
    s_summary = svm["single"]["summary"]
    m_summary = svm["moe"]["summary"]
    s_mse = s_summary["mse"]["mean"]
    m_mse = m_summary["mse"]["mean"]
    s_r2 = s_summary["r2"]["mean"]
    m_r2 = m_summary["r2"]["mean"]
    # Summary as clean title annotation instead of cluttered inset
    ax_a.set_title(f"MoE vs Single: ΔMSE={((m_mse-s_mse)/s_mse*100):.1f}%, ΔR²=+{m_r2-s_r2:.3f}",
                   fontsize=6.5, pad=4)
    panel_label(ax_a, "a")

    # Panel (b): Ablation delta R² (group split)
    ax_b = fig.add_subplot(gs[0, 1])
    # Add MLP masked loss baseline for reference
    baselines = data["baselines"]
    mlp_masked = baselines[baselines["model"] == "MLP (masked loss)"]

    full_r2 = ablations[ablations["variant"] == "full_pure"]["r2_mean"].iloc[0]
    abl_display = ablations.copy()
    abl_display["delta_r2"] = abl_display["r2_mean"] - full_r2

    # Add MLP (masked loss) as reference
    if len(mlp_masked) > 0:
        mlp_row = pd.DataFrame({
            "variant": ["MLP (masked)"],
            "r2_mean": [mlp_masked["r2_mean"].iloc[0]],
            "delta_r2": [mlp_masked["r2_mean"].iloc[0] - full_r2]
        })
        abl_display = pd.concat([abl_display, mlp_row], ignore_index=True)

    # Rename for clarity
    name_map = {
        "full_pure": "Full PC-MG-MoE",
        "no_mask_gate": "w/o mask gate",
        "no_balance": "w/o load balance",
        "hard_routing": "Hard routing",
        "constraints_on": "w/ constraints loss",
        "MLP (masked)": "MLP baseline",
    }
    abl_display["display"] = abl_display["variant"].map(name_map).fillna(abl_display["variant"])
    abl_display = abl_display.sort_values("delta_r2", ascending=True)

    colors_b = []
    for v in abl_display["variant"]:
        if v == "full_pure":
            colors_b.append(C_OURS)
        elif v == "MLP (masked)":
            colors_b.append(C_BASELINE6)
        else:
            colors_b.append(C_BASELINE1)
    ax_b.barh(range(len(abl_display)), abl_display["delta_r2"].values,
              color=colors_b, height=0.6, edgecolor="white", linewidth=0.5)
    ax_b.set_yticks(range(len(abl_display)))
    ax_b.set_yticklabels(abl_display["display"].values)
    ax_b.axvline(0, color=C_GRAY, linewidth=0.6, linestyle="--")
    ax_b.set_xlabel("ΔR² vs. full model")
    ax_b.grid(axis="x", alpha=0.3)
    panel_label(ax_b, "b")

    # Panel (c): Physics violations pre/post
    ax_c = fig.add_subplot(gs[1, 0])
    all_rows = violations[violations["fold"] == "all"].copy()
    table = all_rows.pivot(index="constraint", columns="stage", values="violation_rate")

    constraint_order = ["non_negativity", "mass_balance", "liquid_cuts", "aromatics_hierarchy"]
    constraint_labels = ["Non-negativity", "Mass balance", "Liquid cuts", "Aromatics\nhierarchy"]
    table = table.reindex(constraint_order)

    x = np.arange(len(constraint_order))
    width = 0.32
    pre_bars = ax_c.bar(x - width/2, table["pre"].values, width,
                        label="Before projection", color=C_PRE, edgecolor="white", linewidth=0.5)
    post_bars = ax_c.bar(x + width/2, table["post"].values, width,
                         label="After projection", color=C_POST, edgecolor="white", linewidth=0.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(constraint_labels, fontsize=6)
    ax_c.set_ylabel("Violation rate")
    ax_c.set_ylim(0, 1.15)
    ax_c.legend(loc="upper right", fontsize=6)
    ax_c.grid(axis="y", alpha=0.3)

    # Add value labels on top
    for bar in pre_bars:
        h = bar.get_height()
        if h > 0.01:
            ax_c.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}",
                      ha="center", va="bottom", fontsize=5.5)
    for bar in post_bars:
        h = bar.get_height()
        if h > 0.01:
            ax_c.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}",
                      ha="center", va="bottom", fontsize=5.5)
        else:
            ax_c.text(bar.get_x() + bar.get_width()/2, 0.02, "0",
                      ha="center", va="bottom", fontsize=5.5, color=C_POST)
    panel_label(ax_c, "c")

    # Panel (d): Calibration distortion by target
    ax_d = fig.add_subplot(gs[1, 1])
    dist = distortion[distortion["target"] != "overall"].copy()
    dist["display"] = dist["target"].map(TARGET_DISPLAY)
    dist = dist.sort_values("mean_abs_diff", ascending=True)

    colors_d = [C_OURS if v > 15 else C_BASELINE1 for v in dist["mean_abs_diff"]]
    ax_d.barh(range(len(dist)), dist["mean_abs_diff"].values,
              color=colors_d, height=0.6, edgecolor="white", linewidth=0.5)
    ax_d.set_yticks(range(len(dist)))
    ax_d.set_yticklabels(dist["display"].values)
    ax_d.set_xlabel("Mean absolute distortion (wt.%)")
    ax_d.grid(axis="x", alpha=0.3)

    # Add overall line
    overall = distortion[distortion["target"] == "overall"]["mean_abs_diff"].iloc[0]
    ax_d.axvline(overall, color=C_GRAY, linewidth=0.8, linestyle="--", label=f"Overall: {overall:.1f}")
    ax_d.legend(loc="lower right", fontsize=6)
    panel_label(ax_d, "d")

    fig.savefig(OUT_DIR / "fig4_ablation_physics.pdf")
    fig.savefig(OUT_DIR / "fig4_ablation_physics.png")
    plt.close(fig)
    print("  Figure 4: Ablation + physics done.")


# ══════════════════════════════════════════════════════════
# FIGURE 5: Expert Routing Analysis
# ══════════════════════════════════════════════════════════
def figure5_expert_routing(data):
    """
    Two panels:
    (a) Routing heatmap by regime (aggregated across folds)
    (b) Overall expert utilization pie/bar chart
    """
    routing_regime = data["routing_regime"].copy()
    routing_overall = data["routing_overall"].copy()

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.32))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.5, 1], wspace=0.3)

    # Panel (a): Heatmap by regime
    ax_a = fig.add_subplot(gs[0])

    # Aggregate across folds (weighted by sample_count)
    expert_cols = [c for c in routing_regime.columns if c.startswith("expert_")]
    agg = routing_regime.groupby("regime_id").apply(
        lambda g: pd.Series({
            **{ec: np.average(g[ec], weights=g["sample_count"]) for ec in expert_cols},
            "total_samples": g["sample_count"].sum()
        })
    ).reset_index()
    agg = agg.sort_values("regime_id")

    # Only keep regimes with > 3 samples for clarity
    agg_show = agg[agg["total_samples"] > 3].copy()

    heat = agg_show[expert_cols].values
    regime_labels = [f"Regime {int(r)} (n={int(n)})"
                     for r, n in zip(agg_show["regime_id"], agg_show["total_samples"])]

    im = ax_a.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0.1, vmax=0.5)
    ax_a.set_xticks(np.arange(len(expert_cols)))
    ax_a.set_xticklabels([f"Expert {i}" for i in range(len(expert_cols))], fontsize=6)
    ax_a.set_yticks(np.arange(len(agg_show)))
    ax_a.set_yticklabels(regime_labels, fontsize=6)

    # Add text annotations
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat[i, j]
            color = "white" if val > 0.35 else "black"
            ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.5, color=color)

    cb = plt.colorbar(im, ax=ax_a, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label("Routing weight", fontsize=6)
    panel_label(ax_a, "a")

    # Panel (b): Overall expert utilization
    ax_b = fig.add_subplot(gs[1])
    # Get overall routing from fold="all" if available, otherwise compute
    overall_row = routing_overall[routing_overall["fold"] == "all"]
    if len(overall_row) == 0:
        overall_row = routing_overall.iloc[[-1]]  # last row is usually "all"

    expert_weights = [overall_row[ec].iloc[0] for ec in expert_cols]
    expert_labels_b = [f"Expert {i}" for i in range(len(expert_cols))]

    bars = ax_b.bar(expert_labels_b, [w * 100 for w in expert_weights],
                    color=[C_OURS, C_BASELINE1, C_BASELINE2, C_BASELINE3],
                    edgecolor="white", linewidth=0.5, width=0.6)
    ax_b.set_ylabel("Utilization (%)")
    ax_b.set_ylim(0, 45)
    ax_b.grid(axis="y", alpha=0.3)

    # Add percentage labels
    for bar, w in zip(bars, expert_weights):
        ax_b.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                  f"{w*100:.1f}%", ha="center", va="bottom", fontsize=6, fontweight="bold")

    # Add ideal line
    ax_b.axhline(25, color=C_GRAY, linewidth=0.6, linestyle="--",
                 label="Ideal (25%)")
    ax_b.legend(fontsize=6)
    panel_label(ax_b, "b")

    fig.savefig(OUT_DIR / "fig5_expert_routing.pdf")
    fig.savefig(OUT_DIR / "fig5_expert_routing.png")
    plt.close(fig)
    print("  Figure 5: Expert routing done.")


# ══════════════════════════════════════════════════════════
# FIGURE 6: Inverse Design
# ══════════════════════════════════════════════════════════
def figure6_inverse_design(data):
    """
    Four panels:
    (a) INV-A top candidates: composition bar chart + objective
    (b) INV-B top candidates: composition bar chart + objective
    (c) INV-A sensitivity analysis
    (d) INV-B sensitivity analysis
    """
    inv_a = data["inv_a"].copy()
    inv_b = data["inv_b"].copy()
    inv_a_sens = data["inv_a_sens"].copy()
    inv_b_sens = data["inv_b_sens"].copy()

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.65))
    gs = gridspec.GridSpec(2, 2, hspace=0.55, wspace=0.35)

    poly_cols = ["PE", "PP", "PS", "PVC", "OTHER"]
    poly_colors = ["#E64B35", "#4DBBD5", "#00A087", "#F39B7F", "#8491B4"]
    top_k = 5

    # Panel (a): INV-A top candidates
    ax_a = fig.add_subplot(gs[0, 0])
    inv_a_top = inv_a.head(top_k)
    x = np.arange(top_k)
    bottom = np.zeros(top_k)
    for col, color in zip(poly_cols, poly_colors):
        vals = inv_a_top[col].values
        ax_a.bar(x, vals, bottom=bottom, color=color, label=col, width=0.6,
                 edgecolor="white", linewidth=0.3)
        bottom += vals

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"#{i+1}\n{inv_a_top['temperature_c'].iloc[i]:.0f}°C"
                           for i in range(top_k)], fontsize=5.5)
    ax_a.set_ylabel("Composition (wt.%)")
    ax_a.set_title(f"INV-A: Max aromatics (PS≤10%)\nBest obj: {inv_a_top['objective'].iloc[0]:.2f} wt.%",
                   fontsize=7)
    ax_a.legend(ncol=3, fontsize=5, loc="upper right")
    panel_label(ax_a, "a")

    # Panel (b): INV-B top candidates
    ax_b = fig.add_subplot(gs[0, 1])
    inv_b_top = inv_b.head(top_k)
    x = np.arange(top_k)
    bottom = np.zeros(top_k)
    for col, color in zip(poly_cols, poly_colors):
        vals = inv_b_top[col].values
        ax_b.bar(x, vals, bottom=bottom, color=color, label=col, width=0.6,
                 edgecolor="white", linewidth=0.3)
        bottom += vals

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"#{i+1}\n{inv_b_top['temperature_c'].iloc[i]:.0f}°C"
                           for i in range(top_k)], fontsize=5.5)
    ax_b.set_ylabel("Composition (wt.%)")
    ax_b.set_title(f"INV-B: Max liquid (gas≤20%)\nBest obj: {inv_b_top['objective'].iloc[0]:.2f} wt.%",
                   fontsize=7)
    ax_b.legend(ncol=3, fontsize=5, loc="upper right")
    panel_label(ax_b, "b")

    # Panel (c): INV-A sensitivity
    ax_c = fig.add_subplot(gs[1, 0])
    sens_a = inv_a_sens.copy()
    perturb_order = ["temp_-10", "ps_-2", "ps_2", "temp_10"]
    perturb_labels = ["T-10°C", "PS-2%", "PS+2%", "T+10°C"]
    base_obj = inv_a_top["objective"].iloc[0]

    sens_vals = []
    for p in perturb_order:
        row = sens_a[sens_a["perturb"] == p]
        if len(row) > 0:
            sens_vals.append(row["objective"].iloc[0])
        else:
            sens_vals.append(np.nan)

    delta_vals = [v - base_obj for v in sens_vals]
    colors_c = [C_OURS if d >= 0 else C_BASELINE1 for d in delta_vals]
    ax_c.bar(perturb_labels, delta_vals, color=colors_c, width=0.5,
             edgecolor="white", linewidth=0.5)
    ax_c.axhline(0, color=C_GRAY, linewidth=0.6)
    ax_c.set_ylabel("ΔObjective (wt.%)")
    ax_c.set_title("INV-A sensitivity", fontsize=7)
    ax_c.grid(axis="y", alpha=0.3)
    # Add value labels
    for i, d in enumerate(delta_vals):
        ax_c.text(i, d + (0.005 if d >= 0 else -0.005),
                  f"{d:+.3f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=5.5)
    panel_label(ax_c, "c")

    # Panel (d): INV-B sensitivity
    ax_d = fig.add_subplot(gs[1, 1])
    sens_b = inv_b_sens.copy()
    perturb_order_b = ["temp_-10", "ps_-2", "ps_2", "temp_10"]
    base_obj_b = inv_b_top["objective"].iloc[0]

    sens_vals_b = []
    for p in perturb_order_b:
        row = sens_b[sens_b["perturb"] == p]
        if len(row) > 0:
            sens_vals_b.append(row["objective"].iloc[0])
        else:
            sens_vals_b.append(np.nan)

    delta_vals_b = [v - base_obj_b for v in sens_vals_b]
    colors_d = [C_OURS if d >= 0 else C_BASELINE1 for d in delta_vals_b]
    ax_d.bar(perturb_labels, delta_vals_b, color=colors_d, width=0.5,
             edgecolor="white", linewidth=0.5)
    ax_d.axhline(0, color=C_GRAY, linewidth=0.6)
    ax_d.set_ylabel("ΔObjective (wt.%)")
    ax_d.set_title("INV-B sensitivity", fontsize=7)
    ax_d.grid(axis="y", alpha=0.3)
    for i, d in enumerate(delta_vals_b):
        ax_d.text(i, d + (0.01 if d >= 0 else -0.01),
                  f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=5.5)
    panel_label(ax_d, "d")

    fig.savefig(OUT_DIR / "fig6_inverse_design.pdf")
    fig.savefig(OUT_DIR / "fig6_inverse_design.png")
    plt.close(fig)
    print("  Figure 6: Inverse design done.")


# ══════════════════════════════════════════════════════════
# FIGURE 2b: Missingness Structure
# ══════════════════════════════════════════════════════════
def figure2_missingness(data):
    """
    Three panels:
    (a) Target-wise missingness bar chart
    (b) Observation mask barcode (regime patterns)
    (c) Data retention trade-off
    """
    miss = data["missingness"].copy()
    retention = data["retention"].copy()

    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1.3, 1], wspace=0.55)

    # Panel (a): Target-wise missingness
    ax_a = fig.add_subplot(gs[0])
    miss["display"] = miss["target"].map(TARGET_DISPLAY)
    miss = miss.sort_values("missing_percent", ascending=True)

    colors_a = [C_OURS if v > 50 else C_BASELINE1 for v in miss["missing_percent"]]
    ax_a.barh(range(len(miss)), miss["missing_percent"].values,
              color=colors_a, height=0.6, edgecolor="white", linewidth=0.5)
    ax_a.set_yticks(range(len(miss)))
    ax_a.set_yticklabels(miss["display"].values)
    ax_a.set_xlabel("Missing (%)")
    ax_a.set_xlim(0, 85)
    for i, v in enumerate(miss["missing_percent"]):
        ax_a.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=5.5)
    panel_label(ax_a, "a")

    # Panel (b): Observation mask barcode
    ax_b = fig.add_subplot(gs[1])
    mask_patterns = pd.read_csv(TABLES / "mask_patterns_pppyro_v0.2.1.csv")
    targets_order = ["gas", "liquid", "solid", "gasoline_range", "diesel_range",
                     "wax", "aromatics", "btx", "styrene"]

    # Build binary matrix from mask_9 column (comma-separated 0/1)
    pattern_matrix = []
    regime_labels = []
    sample_counts = []
    for _, row in mask_patterns.iterrows():
        mask_str = str(row["mask_9"])
        pattern = [int(x.strip()) for x in mask_str.split(",")]
        pattern_matrix.append(pattern)
        regime_labels.append(f"R{int(row['regime_id'])} (n={int(row['count'])})")
        sample_counts.append(row["count"])

    pattern_matrix = np.array(pattern_matrix)
    sample_counts = np.array(sample_counts)
    # Sort by sample count descending
    order = np.argsort(sample_counts)[::-1]
    pattern_matrix = pattern_matrix[order]
    regime_labels = [regime_labels[i] for i in order]

    # Custom colormap: white=missing, colored=observed
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#F0F0F0", C_OURS])
    ax_b.imshow(pattern_matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    ax_b.set_xticks(np.arange(len(targets_order)))
    ax_b.set_xticklabels([TARGET_DISPLAY.get(t, t) for t in targets_order],
                         rotation=45, ha="right", fontsize=5.5)
    ax_b.set_yticks(np.arange(len(regime_labels)))
    ax_b.set_yticklabels(regime_labels, fontsize=5.5)
    panel_label(ax_b, "b")

    # Panel (c): Data retention trade-off
    ax_c = fig.add_subplot(gs[2])
    # Build manually: complete case (31 samples, 9 targets), macro only (282, 3), ours (282, 9)
    ret_data = pd.DataFrame({
        "strategy": ["Complete\ncase", "Macro\nonly", "PC-MG-\nMoE"],
        "samples": [31, 282, 282],
        "targets": [9, 3, 9],
    })

    colors_c = [C_BASELINE1, C_BASELINE1, C_OURS]
    bars = ax_c.bar(range(len(ret_data)), ret_data["samples"].values,
                    color=colors_c, width=0.55, edgecolor="white", linewidth=0.5)
    ax_c.set_xticks(range(len(ret_data)))
    ax_c.set_xticklabels(ret_data["strategy"].values, fontsize=5.5)
    ax_c.set_ylabel("Retained samples")

    for i, (bar, tgt) in enumerate(zip(bars, ret_data["targets"])):
        ax_c.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                  f"{int(tgt)} targets", ha="center", fontsize=5.5, fontweight="bold")
    panel_label(ax_c, "c")

    fig.savefig(OUT_DIR / "fig2_missingness.pdf")
    fig.savefig(OUT_DIR / "fig2_missingness.png")
    plt.close(fig)
    print("  Figure 2: Missingness structure done.")


# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════
def main():
    setup_nature_style()
    print("Loading data...")
    data = load_all_data()
    print("Generating Nature Communications figures...\n")

    figure2_missingness(data)
    figure3_baseline_comparison(data)
    figure4_ablation_studies(data)
    figure5_expert_routing(data)
    figure6_inverse_design(data)

    print(f"\nAll figures saved to {OUT_DIR}/")
    print("Files:")
    for f in sorted(OUT_DIR.glob("*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
