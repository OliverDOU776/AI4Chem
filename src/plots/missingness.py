"""Missing data visualization functions."""

from typing import Optional, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

__all__ = ["plot_missingness"]


def plot_missingness(
    df: pd.DataFrame,
    max_rows: int = 300,
    sort_cols: bool = True,
    sort_rows: bool = False,
    cmap: str = "binary",
    figsize: tuple = (14, 10),
    random_state: int = 42,
) -> tuple[plt.Axes, plt.Axes]:
    """
    更友好的缺失值可视化：
    1. 按缺失率降序/自定义排序列
    2. 黑白矩阵不再插值 (interpolation='none')
    3. 支持行、列聚类排序
    4. 留出参数方便调样式
    """
    fig, (ax_bar, ax_mat) = plt.subplots(2, 1, figsize=figsize,
                                         gridspec_kw={"height_ratios": [1, 2]})

    # ── 1. 条形图 ───────────────────────────────────
    missing_pct = df.isna().mean().mul(100)
    if sort_cols:
        missing_pct = missing_pct.sort_values(ascending=False)
    sns.barplot(x=missing_pct.values,
                y=missing_pct.index,
                color="#e74c3c",
                ax=ax_bar)
    ax_bar.set_title("Missing Values by Column (%)")
    ax_bar.set_xlabel("Percentage")
    ax_bar.set_ylabel("")
    ax_bar.grid(axis="x", ls="--", lw=.5)

    # ── 2. 黑白矩阵 ─────────────────────────────────
    miss = df.isna()
    # 可选：对行/列做简单层次聚类，观察模式
    if sort_cols:
        miss = miss[missing_pct.index]          # 按条形图同样顺序排列
    if sort_rows:
        row_order = miss.sum(axis=1).sort_values(ascending=False).index
        miss = miss.loc[row_order]

    if len(miss) > max_rows:
        miss = miss.sample(max_rows, random_state=random_state)

    ax_mat.imshow(miss.T,
                  aspect="auto",
                  interpolation="none",
                  cmap=cmap)
    ax_mat.set_yticks(np.arange(miss.shape[1]))
    ax_mat.set_yticklabels(miss.columns, fontsize=8)
    ax_mat.set_xticks([])
    ax_mat.set_title("Missing-value Pattern (sampled)")
    ax_mat.set_xlabel("Row Index")
    ax_mat.set_ylabel("")

    # 加一个自定义图例
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor="white", edgecolor="k", label="Missing"),
                    Patch(facecolor="black", edgecolor="k", label="Present")]
    ax_mat.legend(handles=legend_elems, loc="upper right", frameon=False)

    plt.tight_layout()
    return ax_bar, ax_mat
