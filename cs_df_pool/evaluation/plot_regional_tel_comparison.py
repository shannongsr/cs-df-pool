#!/usr/bin/env python3
"""Plot cumulative price-weighted loss for the frozen VIC/NSW regional comparison.

The figure complements the regional relative-loss-reduction plot: it keeps each region in a
separate panel, uses the paired three-seed loss summaries, and never pools loss
across regions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "results" / "figures"

from cs_df_pool.plotting import (  # noqa: E402
    PALETTE,
    add_bar_value_labels,
    add_panel_label,
    apply_paper_style,
    save_figure,
    style_axes,
)


METHODS = ["CS–DF-Pool", "Cost-sensitive CQR–TCN"]
COLORS = [PALETTE["direct"], PALETTE["cfd"]]


def load_region_results() -> dict[str, pd.DataFrame]:
    """Load the frozen final economic outputs without refitting anything."""
    vic = pd.read_csv(ROOT / "results/tables/notrust_main_economic_by_seed.csv")
    vic = vic[vic["penalty_ratio"].eq("2:1")].copy()
    vic_main = vic[vic["method"].eq("CS_DFPool_unconstrained")].set_index("seed")
    vic_frame = pd.DataFrame(
        {
            "main": vic_main["TEL_AUD_equivalent"],
            "reference": vic_main["cost_sensitive_TEL_AUD_equivalent"],
        }
    )

    nsw = pd.read_csv(ROOT / "results/gateC_nsw/tables/gateC_nsw_economic_by_seed.csv")
    nsw_main = nsw[nsw["method"].eq("CS_DFPool")].set_index("seed")
    nsw_reference = nsw[nsw["method"].eq("CostSensitive")].set_index("seed")
    nsw_frame = pd.DataFrame(
        {
            "main": nsw_main["TEL_AUD_equivalent"],
            "reference": nsw_reference["TEL_AUD_equivalent"],
        }
    )
    return {"VIC": vic_frame, "NSW": nsw_frame}


def summarize(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float, float]:
    means = frame[["main", "reference"]].mean(axis=0).to_numpy(float) / 1e6
    sds = frame[["main", "reference"]].std(axis=0, ddof=1).to_numpy(float) / 1e6
    evc = float((1.0 - frame["main"] / frame["reference"]).mean() * 100.0)
    tel_reduction = float((frame["reference"] - frame["main"]).mean() / 1e6)
    return means, sds, evc, tel_reduction


def main() -> None:
    regional = load_region_results()
    summaries = {region: summarize(frame) for region, frame in regional.items()}
    ymax = max(float(np.max(means + sds)) for means, sds, _, _ in summaries.values())

    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.55), sharey=True, constrained_layout=True)

    for ax, region, panel_label in zip(axes, ["VIC", "NSW"], ["(a)", "(b)"]):
        means, sds, evc, tel_reduction = summaries[region]
        x = np.arange(len(METHODS))
        bars = ax.bar(
            x,
            means,
            yerr=sds,
            color=COLORS,
            edgecolor="#222222",
            linewidth=0.8,
            capsize=4,
            error_kw={"elinewidth": 1.1, "capthick": 1.1},
            zorder=3,
        )
        ax.set_xticks(x, METHODS)
        ax.set_xlabel("Method")
        ax.set_ylim(0.0, ymax * 1.27)
        ax.text(
            0.5,
            0.96,
            f"Relative reduction = +{evc:.2f}%\nLoss reduction = {tel_reduction:.2f} million",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color=PALETTE["annotation"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=20,
        )
        add_panel_label(ax, panel_label)
        add_bar_value_labels(ax, bars, formatter="{:.2f}", fontsize=9.0, offset_fraction=0.012)
        style_axes(ax)

    axes[0].set_ylabel("Cumulative price-weighted asymmetric loss (million AUD)")
    fig.legend(
        handles=[axes[0].patches[0], axes[0].patches[1]],
        labels=METHODS,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        fontsize=9.0,
    )
    save_figure(fig, FIGURE_DIR / "regional_tel_comparison")
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / 'regional_tel_comparison.pdf'}")
    print(f"Saved {FIGURE_DIR / 'regional_tel_comparison.png'}")


if __name__ == "__main__":
    main()
