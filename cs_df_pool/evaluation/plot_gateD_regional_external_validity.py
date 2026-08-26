#!/usr/bin/env python3
"""Plot the frozen VIC-primary/NSW-regional-replication regional validity summary.

The figure uses only the Gate D regional summary.  It reports three-seed
means with sample standard deviations and is intentionally not a per-seed
plot or a pooled-TEL comparison.
"""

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


REGIONS = ["VIC", "NSW"]
LABELS = ["VIC\n(primary)", "NSW\n(regional replication)"]
COLORS = [PALETTE["direct"], PALETTE["safe"]]


def draw_panel(ax, frame: pd.DataFrame, *, mean_col: str, sd_col: str, title: str, ylabel: str) -> None:
    means = frame[mean_col].to_numpy(float)
    errors = frame[sd_col].to_numpy(float)
    x = np.arange(len(frame))
    bars = ax.bar(
        x,
        means,
        yerr=errors,
        color=COLORS,
        edgecolor="#222222",
        linewidth=0.8,
        capsize=4,
        error_kw={"elinewidth": 1.1, "capthick": 1.1},
        zorder=3,
    )
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle="--", linewidth=1.0, zorder=2)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel(ylabel)
    ymax = float(np.max(means + errors))
    ax.set_ylim(min(0.0, float(np.min(means - errors)) * 1.12), max(1.0, ymax * 1.28))
    style_axes(ax)
    add_panel_label(ax, "(a)" if mean_col == "EVC_mean_pct" else "(b)")
    add_bar_value_labels(ax, bars, formatter="{:.1f}", fontsize=9.0)


def main() -> None:
    apply_paper_style(scale=1.0)
    summary = pd.read_csv(TABLE_DIR / "gateD_regional_summary.csv")
    summary["region"] = pd.Categorical(summary["region"], categories=REGIONS, ordered=True)
    summary = summary.sort_values("region").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.45), constrained_layout=True)
    draw_panel(
        axes[0],
        summary,
        mean_col="EVC_mean_pct",
        sd_col="EVC_sd_pct",
        title="Full test period",
        ylabel="Relative reduction in price-weighted asymmetric loss (%)",
    )
    draw_panel(
        axes[1],
        summary,
        mean_col="tail_trim_0.5pct_EVC_mean_pct",
        sd_col="tail_trim_0.5pct_EVC_sd_pct",
        title="After removing top 0.5% |RRP|",
        ylabel="Relative reduction in price-weighted asymmetric loss (%)",
    )
    save_figure(fig, FIGURE_DIR / "regional_external_validity")
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / 'regional_external_validity.pdf'}")
    print(f"Saved {FIGURE_DIR / 'regional_external_validity.png'}")


if __name__ == "__main__":
    main()
