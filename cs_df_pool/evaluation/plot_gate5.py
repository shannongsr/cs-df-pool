#!/usr/bin/env python3
"""Publication-style Gate 5 figures using project_transfer_kit."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
PREDICTION_DIR = ROOT / "results" / "predictions"
DATA_PATH = ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"
from cs_df_pool.plotting import PALETTE, add_bar_value_labels, add_panel_label, apply_paper_style, save_figure, style_axes


RATIOS = ["1:1", "2:1", "3:1", "1:2", "1:3"]
PRIMARY = "CS_DFPool_unconstrained"


def main() -> None:
    apply_paper_style(scale=1.0)
    main_results = pd.read_csv(TABLE_DIR / "main_results.csv")
    economic_by_seed = pd.read_csv(TABLE_DIR / "economic_baselines_by_seed.csv")
    robustness = pd.read_csv(TABLE_DIR / "notrust_main_robustness_summary.csv")

    # The main-text economic figure uses two complementary views of the same
    # frozen five-ratio experiment: relative loss reduction and absolute
    # price-weighted loss scale. Retired development variants are not mixed
    # into this publication-facing evidence figure.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35), constrained_layout=True)
    primary = main_results[main_results["method"].eq(PRIMARY)].copy()
    primary["penalty_ratio"] = pd.Categorical(primary["penalty_ratio"], categories=RATIOS, ordered=True)
    primary = primary.sort_values("penalty_ratio")
    x = np.arange(len(RATIOS))
    ax = axes[0]
    ax.errorbar(
        x,
        primary["EVC_mean_pct_vs_cost_sensitive"],
        yerr=primary["EVC_sd_pct_vs_cost_sensitive"],
        marker="o",
        linewidth=1.9,
        markersize=4.2,
        color=PALETTE["direct"],
        capsize=3,
        elinewidth=1.0,
        label="CS–DF-Pool",
    )
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=1.0)
    ax.set_xticks(x, RATIOS)
    ax.set_xlabel("Underprediction:overprediction penalty ratio")
    ax.set_ylabel("Relative reduction in price-weighted asymmetric loss (%)")
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="best", fontsize=9.0)

    cost_sensitive = economic_by_seed[economic_by_seed["method"].eq("CostSensitive")].copy()
    cost_sensitive["penalty_ratio"] = pd.Categorical(
        cost_sensitive["penalty_ratio"], categories=RATIOS, ordered=True
    )
    cost_sensitive = (
        cost_sensitive.groupby("penalty_ratio", observed=True)["TEL_AUD_equivalent"]
        .agg(["mean", "std"])
        .reindex(RATIOS)
    )
    ax = axes[1]
    ax.errorbar(
        x,
        primary["TEL_mean_AUD_equivalent"] / 1e6,
        yerr=primary["TEL_sd_AUD_equivalent"] / 1e6,
        marker="o",
        linewidth=1.9,
        markersize=4.2,
        color=PALETTE["direct"],
        capsize=3,
        elinewidth=1.0,
        label="CS–DF-Pool",
    )
    ax.errorbar(
        x,
        cost_sensitive["mean"] / 1e6,
        yerr=cost_sensitive["std"].fillna(0.0) / 1e6,
        marker="s",
        linewidth=1.7,
        markersize=4.0,
        color=PALETTE["conditional"],
        capsize=3,
        elinewidth=1.0,
        label="Cost-sensitive CQR–TCN",
    )
    ax.set_xticks(x, RATIOS)
    ax.set_xlabel("Underprediction:overprediction penalty ratio")
    ax.set_ylabel("Cumulative price-weighted asymmetric loss (million AUD)")
    style_axes(ax)
    add_panel_label(ax, "(b)")
    ax.legend(loc="best", fontsize=9.0)
    save_figure(fig, FIGURE_DIR / "evc_penalty_ratios")
    plt.close(fig)

    # Main-text state diagnostic. Incomplete calendar-season groups are kept in
    # the supplement as test-period month groups rather than being presented as
    # seasonal robustness evidence.
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 3.55), constrained_layout=True)
    regimes = ["price_low", "price_mid", "price_high", "uncertainty_low", "uncertainty_mid",
               "uncertainty_high", "negative_price", "extreme_abs_price_train_q99"]
    labels = ["Low price", "Medium price", "High price", "Low uncertainty", "Medium uncertainty", "High uncertainty",
              "Negative price", "Extreme price"]
    view = robustness[(robustness["method"].eq(PRIMARY)) & robustness["regime"].isin(regimes)].copy()
    view["regime"] = pd.Categorical(view["regime"], categories=regimes, ordered=True)
    view = view.sort_values("regime")
    bars = ax.bar(np.arange(len(view)), view["EVC_mean_pct_vs_cost_sensitive"],
                  yerr=view["EVC_sd_pct_vs_cost_sensitive"].fillna(0.0), color=PALETTE["direct"],
                  capsize=3, edgecolor="black", linewidth=0.8, error_kw={"elinewidth": 1.0})
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=1.0)
    ax.set_xticks(np.arange(len(view)), labels, rotation=35, ha="right")
    ax.set_ylabel("Relative reduction in price-weighted asymmetric loss (%)")
    style_axes(ax)
    add_bar_value_labels(ax, bars, formatter="{:.1f}", fontsize=9.0)
    save_figure(fig, FIGURE_DIR / "regime_analysis")
    plt.close(fig)

    # Representative test period for seed 17 around a high-price event.
    data = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).sort_values("timestamp")
    hybrid = pd.read_csv(PREDICTION_DIR / "notrust_cs_dfpool_seed17_test.csv", parse_dates=["timestamp"])
    gate3 = pd.read_csv(PREDICTION_DIR / "gate3_decisions_all_seeds.csv", parse_dates=["timestamp"])
    gate3 = gate3[gate3["seed"].eq(17)].sort_values("timestamp").reset_index(drop=True)
    frame = data[data["timestamp"].isin(hybrid["timestamp"])].sort_values("timestamp").reset_index(drop=True)
    # Select a fixed, reproducible three-day window containing the largest
    # absolute price in the test period.
    extreme_idx = int(np.argmax(np.abs(frame["rrp_AUD_per_MWh"].to_numpy(float))))
    start = max(0, extreme_idx - 48)
    stop = min(len(frame), start + 144)
    view_data = frame.iloc[start:stop].copy()
    view_hybrid = hybrid.iloc[start:stop].copy()
    view_gate3 = gate3.iloc[start:stop].copy()
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.85), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.0, 0.85]})
    ax = axes[0]
    xdates = view_data["timestamp"]
    ax.fill_between(xdates, view_hybrid["q10"], view_hybrid["q90"], color=PALETTE["direct"], alpha=0.16, label="CS–DF-Pool interval")
    ax.plot(xdates, view_data["wind_generation_MWh"], color=PALETTE["annotation"], linewidth=1.3, label="Actual wind")
    ax.plot(xdates, view_hybrid["q50"], color=PALETTE["direct"], linewidth=1.8, label=r"CS–DF-Pool $q_{0.5}$")
    ax.plot(xdates, view_gate3["CostSensitive"], color=PALETTE["risk"], linewidth=1.2, linestyle="--", label="Cost-sensitive CQR–TCN")
    ax.set_ylabel("Wind generation (MWh)")
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="upper left", ncol=2, fontsize=9.0)
    ax = axes[1]
    ax.plot(xdates, view_data["rrp_AUD_per_MWh"], color=PALETTE["risk"], linewidth=1.2)
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=0.9)
    ax.set_ylabel("RRP\n(AUD/MWh)")
    ax.set_xlabel("Timestamp")
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    style_axes(ax)
    add_panel_label(ax, "(b)")
    save_figure(fig, FIGURE_DIR / "representative_time_series")
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / 'evc_penalty_ratios.png'}")
    print(f"Saved {FIGURE_DIR / 'regime_analysis.png'}")
    print(f"Saved {FIGURE_DIR / 'representative_time_series.png'}")


if __name__ == "__main__":
    main()
