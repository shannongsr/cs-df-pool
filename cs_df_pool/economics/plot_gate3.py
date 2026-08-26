#!/usr/bin/env python3
"""Publication-style Gate 3 economic baseline figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
from cs_df_pool.plotting import PALETTE, add_bar_value_labels, add_panel_label, apply_paper_style, save_figure, style_axes


METHOD_ORDER = ["Persistence", "FixedBias", "PriceThreshold", "CostSensitive", "InterpolatedDecisionQuantile"]
LABELS = {
    "Persistence": "Persistence",
    "FixedBias": "Fixed bias",
    "PriceThreshold": "Price threshold",
    "CostSensitive": "Cost-sensitive",
    "InterpolatedDecisionQuantile": "Interpolated decision quantile",
}
COLORS = {
    "Persistence": PALETTE["annotation"],
    "FixedBias": PALETTE["safe"],
    "PriceThreshold": PALETTE["unsafe"],
    "CostSensitive": PALETTE["direct"],
    "InterpolatedDecisionQuantile": PALETTE["risk"],
}
RATIO_ORDER = ["1:1", "2:1", "3:1", "1:2", "1:3"]


def main() -> None:
    summary = pd.read_csv(TABLE_DIR / "economic_baselines.csv")
    summary["penalty_ratio"] = pd.Categorical(summary["penalty_ratio"], categories=RATIO_ORDER, ordered=True)
    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), constrained_layout=True)

    ax = axes[0]
    for method in METHOD_ORDER:
        frame = summary[summary["method"].eq(method)].sort_values("penalty_ratio")
        ax.plot(np.arange(len(RATIO_ORDER)), frame["EVC_mean_pct_vs_primary"], marker="o",
                linewidth=1.8, markersize=4.0, color=COLORS[method], label=LABELS[method])
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle="--", linewidth=1.0)
    ax.set_xticks(np.arange(len(RATIO_ORDER)), RATIO_ORDER)
    ax.set_xlabel("Under:over penalty ratio")
    ax.set_ylabel("Relative loss reduction vs Adaptive CQR-TCN (%)")
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="best", frameon=False, fontsize=9.0)

    ax = axes[1]
    main = summary[summary["penalty_ratio"].eq("2:1")].set_index("method").reindex(
        ["AdaptiveCQR_TCN", *METHOD_ORDER]
    ).dropna(subset=["TEL_mean_AUD_equivalent"])
    bars = ax.bar(np.arange(len(main)), main["TEL_mean_AUD_equivalent"] / 1e6,
                  color=[PALETTE["direct"] if m == "AdaptiveCQR_TCN" else COLORS[m] for m in main.index],
                  yerr=main["TEL_sd_AUD_equivalent"].fillna(0.0) / 1e6,
                  capsize=3, edgecolor="white", linewidth=0.7,
                  error_kw={"elinewidth": 1.0})
    ax.set_xticks(np.arange(len(main)), ["Adaptive\nCQR-TCN" if m == "AdaptiveCQR_TCN" else LABELS[m] for m in main.index],
                  rotation=35, ha="right")
    ax.set_ylabel("Cumulative price-weighted loss (million AUD)")
    style_axes(ax)
    add_panel_label(ax, "(b)")
    add_bar_value_labels(ax, bars, formatter="{:.1f}", fontsize=9.0)
    save_figure(fig, FIGURE_DIR / "gate3_economic_baselines")
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / 'gate3_economic_baselines.png'}")


if __name__ == "__main__":
    main()
