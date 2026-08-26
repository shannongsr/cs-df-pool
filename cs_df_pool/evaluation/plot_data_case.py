#!/usr/bin/env python3
"""Create the manuscript data-case figure from the processed NEM files.

The window is fixed before plotting: the first 14 complete calendar days of
the test period.  The figure is descriptive only and does not use predictions
or fit any model or economic parameter.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "results" / "figures"

from cs_df_pool.plotting import (  # noqa: E402
    PALETTE,
    add_panel_label,
    apply_paper_style,
    save_figure,
    style_axes,
)


START = pd.Timestamp("2020-11-24 00:00:00")
END = pd.Timestamp("2020-12-08 00:00:00")
REGIONS = ["VIC", "NSW"]


def load_window(region: str) -> pd.DataFrame:
    path = DATA_DIR / f"{region}_NEM_30min_2017-2021.csv"
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame[(frame["timestamp"] >= START) & (frame["timestamp"] < END)].copy()
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    expected = int((END - START) / pd.Timedelta(minutes=30))
    if len(frame) != expected:
        raise AssertionError(f"{region}: expected {expected} records, found {len(frame)}")
    return frame


def format_time_axis(ax) -> None:
    ax.set_xlim(START, END - pd.Timedelta(minutes=30))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=0)


def main() -> None:
    frames = {region: load_window(region) for region in REGIONS}
    apply_paper_style(scale=1.0)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8.35, 5.25),
        sharex=True,
        constrained_layout=True,
    )

    wind_color = PALETTE["direct"]
    price_color = PALETTE["conditional"]
    panel_specs = [
        (0, 0, "VIC", "wind_generation_MWh", "VIC wind generation", "Wind generation (MWh)", "(a) VIC"),
        (0, 1, "NSW", "wind_generation_MWh", "NSW wind generation", "Wind generation (MWh)", "(b) NSW"),
        (1, 0, "VIC", "rrp_AUD_per_MWh", "VIC regional reference price", "RRP (AUD/MWh)", "(c) VIC"),
        (1, 1, "NSW", "rrp_AUD_per_MWh", "NSW regional reference price", "RRP (AUD/MWh)", "(d) NSW"),
    ]

    for row, col, region, column, title, ylabel, label in panel_specs:
        ax = axes[row, col]
        frame = frames[region]
        color = wind_color if column == "wind_generation_MWh" else price_color
        ax.plot(
            frame["timestamp"],
            frame[column],
            color=color,
            linewidth=1.15,
            alpha=0.92,
            zorder=3,
        )
        if column == "rrp_AUD_per_MWh":
            # Preserve both negative prices and rare positive spikes without
            # allowing the spikes to flatten the ordinary price variation.
            ax.set_yscale("symlog", linthresh=50.0, linscale=0.9, base=10)
            ax.axhline(0.0, color=PALETTE["annotation"], linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
        ax.set_ylabel(ylabel)
        if row == 1:
            ax.set_xlabel("Time (2020)")
        format_time_axis(ax)
        style_axes(ax)
        add_panel_label(ax, label)

    output = FIGURE_DIR / "data_case_time_series"
    png_path, pdf_path = save_figure(fig, output)
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
