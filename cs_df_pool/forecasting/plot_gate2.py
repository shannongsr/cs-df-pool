#!/usr/bin/env python3
"""Publication-style Gate 2 figures.

The plotting layer is intentionally separate from training and uses the
project_transfer_kit journal style helper for every saved figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TABLE_DIR = RESULTS / "tables"
PREDICTION_DIR = RESULTS / "predictions"
FIGURE_DIR = RESULTS / "figures"
from cs_df_pool.plotting import PALETTE, add_bar_value_labels, add_panel_label, apply_paper_style, save_figure, style_axes


METHOD_LABELS = {
    "Persistence": "Persistence",
    "SeasonalPersistence": "Seasonal\nPersistence",
    "TCN_CQR": "CQR-TCN",
}
METHOD_COLORS = {
    "Persistence": PALETTE["direct"],
    "SeasonalPersistence": PALETTE["conditional"],
    "TCN_CQR": PALETTE["risk"],
}


def plot_calibration() -> None:
    calibration = pd.read_csv(TABLE_DIR / "interval_calibration.csv")
    references = calibration[
        (calibration["regime_type"] == "all")
        & (calibration["regime"] == "all")
        & (calibration["method"].isin(["Persistence", "SeasonalPersistence"]))
    ][["method", "split", "PICP", "PINAW"]]
    current = pd.read_csv(TABLE_DIR / "model_comparison_metrics.csv")
    current = current[
        (current["model"] == "TCN_CQR") & (current["split"].isin(["validation", "test"]))
    ][["model", "split", "PICP", "PINAW"]].rename(columns={"model": "method"})
    all_rows = pd.concat([references, current], ignore_index=True)
    methods = ["Persistence", "SeasonalPersistence", "TCN_CQR"]
    splits = ["validation", "test"]
    x = np.arange(len(methods), dtype=float)
    width = 0.34

    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.05), constrained_layout=True)
    for panel, metric, ylabel, title, ylim in [
        (axes[0], "PICP", "PICP", "Empirical interval coverage", (0, 1.02)),
        (axes[1], "PINAW", "PINAW (train-range normalized)", "Interval width", (0, max(0.70, float(all_rows["PINAW"].max()) * 1.15))),
    ]:
        for i, split in enumerate(splits):
            values = [float(all_rows[(all_rows.method == method) & (all_rows.split == split)][metric].mean())
                      for method in methods]
            errors = [float(all_rows[(all_rows.method == method) & (all_rows.split == split)][metric].std(ddof=1))
                      if len(all_rows[(all_rows.method == method) & (all_rows.split == split)]) > 1 else 0.0
                      for method in methods]
            panel.bar(x + (i - 0.5) * width, values, width=width,
                      color=[METHOD_COLORS[m] for m in methods], edgecolor="white", linewidth=0.7,
                      alpha=0.92 if split == "validation" else 0.60,
                      hatch=None if split == "validation" else "//",
                      yerr=errors, error_kw={"elinewidth": 0.8, "capsize": 2.0},
                      label=split.capitalize())
        panel.set_ylabel(ylabel)
        panel.set_xticks(x, [METHOD_LABELS[m] for m in methods])
        panel.set_ylim(*ylim)
        if metric == "PICP":
            panel.axhline(0.8, color=PALETTE["annotation"], linestyle="--", linewidth=1.1,
                          label="Nominal 80%")
            panel.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
        else:
            panel.yaxis.set_major_formatter(lambda value, pos: f"{value:.2f}")
        style_axes(panel)
    add_bar_value_labels(axes[0], axes[0].patches, formatter=lambda value: f"{value:.0%}", fontsize=9.0)
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    axes[0].legend(loc="lower left", frameon=False, handlelength=1.6)
    save_figure(fig, FIGURE_DIR / "forecast_calibration")
    plt.close(fig)


def plot_example() -> None:
    predictions = pd.read_csv(PREDICTION_DIR / "tcn_seed17_test.csv", parse_dates=["timestamp"])
    view = predictions.iloc[:96].copy()
    apply_paper_style(scale=1.0)
    fig, ax = plt.subplots(1, 1, figsize=(7.25, 3.1), constrained_layout=True)
    x = view["timestamp"]
    ax.fill_between(x, view["q10"].to_numpy(), view["q90"].to_numpy(),
                    color=PALETTE["risk"], alpha=0.18, linewidth=0, label="80% interval")
    ax.plot(x, view["actual_wind_generation_MWh"], color=PALETTE["direct"], linewidth=1.35,
            label="Observed wind generation")
    ax.plot(x, view["q50"], color=PALETTE["risk"], linewidth=1.25,
            label="TCN median")
    ax.set_ylabel("Wind generation (MWh / 30 min)")
    ax.set_xlabel("Test-period timestamp")
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="upper left", ncol=3, handlelength=1.8)
    save_figure(fig, FIGURE_DIR / "forecast_example")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_calibration()
    plot_example()
    print(f"Saved figures under {FIGURE_DIR}")


if __name__ == "__main__":
    main()
