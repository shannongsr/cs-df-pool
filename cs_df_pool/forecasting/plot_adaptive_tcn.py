#!/usr/bin/env python3
"""Publication-style comparison of static and rolling adaptive CQR-TCN."""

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


def main() -> None:
    metrics = pd.read_csv(TABLE_DIR / "adaptive_tcn_metrics.csv")
    summary = metrics.groupby("variant").agg(
        pinball_mean=("pinball_loss_MWh", "mean"),
        pinball_sd=("pinball_loss_MWh", "std"),
        picp_mean=("PICP", "mean"),
        picp_sd=("PICP", "std"),
        pinaw_mean=("PINAW", "mean"),
        pinaw_sd=("PINAW", "std"),
        mae_mean=("mae_MWh", "mean"),
        mae_sd=("mae_MWh", "std"),
        n_seeds=("seed", "nunique"),
    ).reindex(["static", "rolling"])
    summary.to_csv(TABLE_DIR / "adaptive_tcn_summary.csv")

    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.05), constrained_layout=True)
    x = np.arange(len(summary))
    labels = ["Static CQR", "Adaptive CQR"]
    colors = [PALETTE["annotation"], PALETTE["direct"]]

    ax = axes[0]
    bars = ax.bar(x, summary["picp_mean"], color=colors, edgecolor="white", linewidth=0.7,
                  yerr=summary["picp_sd"], capsize=3, error_kw={"elinewidth": 1.0})
    ax.axhline(0.8, color=PALETTE["unsafe"], linestyle="--", linewidth=1.1, label="Nominal 80%")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Test PICP")
    ax.set_ylim(0.70, 0.84)
    ax.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    style_axes(ax)
    add_panel_label(ax, "(a)")
    add_bar_value_labels(ax, bars, formatter=lambda value: f"{value:.1%}", fontsize=9.0)
    ax.legend(loc="lower right", frameon=False)

    ax = axes[1]
    bars = ax.bar(x, summary["pinaw_mean"], color=colors, edgecolor="white", linewidth=0.7,
                  yerr=summary["pinaw_sd"], capsize=3, error_kw={"elinewidth": 1.0})
    ax.set_xticks(x, labels)
    ax.set_ylabel("Test PINAW")
    ax.set_ylim(0.0, 0.11)
    style_axes(ax)
    add_panel_label(ax, "(b)")
    add_bar_value_labels(ax, bars, formatter=lambda value: f"{value:.3f}", fontsize=9.0)

    save_figure(fig, FIGURE_DIR / "adaptive_tcn_comparison")
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / 'adaptive_tcn_comparison.png'}")


if __name__ == "__main__":
    main()
