#!/usr/bin/env python3
"""Additional manuscript figures for the frozen CS--DF-Pool results.

The script only reads frozen predictions and result tables.  It does not
retrain any forecasting model or refit any economic decision on the test set.
All figures are saved as vector-first PDFs plus PNG previews using the
project_transfer_kit plotting helper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
PREDICTION_DIR = ROOT / "results" / "predictions"
LOSS_DIR = ROOT / "results" / "economic_losses"
FIGURE_DIR = ROOT / "results" / "figures"
sys.path.insert(0, str(ROOT))
from cs_df_pool.plotting import (  # noqa: E402
    PALETTE,
    add_panel_label,
    apply_paper_style,
    save_figure,
    style_axes,
)

from cs_df_pool.economics.losses import asymmetric_exposure_loss  # noqa: E402


SEEDS = [17, 23, 31]
RATIOS = ["1:1", "2:1", "3:1", "1:2", "1:3"]
MODEL_LABELS = {
    0: "CQR–TCN",
    1: "Lightweight PatchTST",
    2: "HGB-Quantile",
    3: "LightGBM-Quantile",
    4: "BiGRU",
    5: "LSTM",
}
SEED_COLORS = [PALETTE["direct"], PALETTE["safe"], PALETTE["conditional"]]


def plot_mechanism() -> None:
    weights = pd.read_csv(TABLE_DIR / "notrust_main_weights.csv")
    weights["model"] = weights["model_index"].map(MODEL_LABELS)
    pivot = weights.pivot(index="seed", columns="model", values="weight").fillna(0.0)
    pivot = pivot.reindex(index=SEEDS, columns=list(MODEL_LABELS.values()), fill_value=0.0)
    weight_mean = pivot.mean(axis=0)
    weight_sd = pivot.std(axis=0, ddof=1)

    economic = pd.read_csv(TABLE_DIR / "notrust_main_economic_by_seed.csv")
    economic = economic[economic["penalty_ratio"].isin(RATIOS)].copy()
    economic["penalty_ratio"] = pd.Categorical(economic["penalty_ratio"], RATIOS, ordered=True)

    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35), constrained_layout=True)

    ax = axes[0]
    labels = ["CQR–TCN", "Lightweight PatchTST", "HGB-Quantile", "LightGBM-Quantile", "BiGRU", "LSTM"]
    colors = [PALETTE["direct"], PALETTE["safe"]] + [PALETTE["candidate"]] * 4
    x = np.arange(len(labels))
    bars = ax.bar(x, weight_mean.to_numpy(), yerr=weight_sd.to_numpy(), width=0.64,
                  color=colors, edgecolor="black", linewidth=0.75, capsize=3,
                  error_kw={"elinewidth": 1.0, "capthick": 1.0})
    for bar, value, spread in zip(bars, weight_mean.to_numpy(), weight_sd.to_numpy()):
        if value > 0.02:
            ax.text(bar.get_x() + bar.get_width() / 2, value + spread + 0.035,
                    f"{value:.2f}±{spread:.2f}", ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color=PALETTE["annotation"], zorder=20)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Mean pooling weight")
    style_axes(ax)
    add_panel_label(ax, "(a)")

    ax = axes[1]
    x = np.arange(len(RATIOS))
    shift = economic.groupby("penalty_ratio", observed=True)["delta_MWh"].agg(["mean", "std"]).reindex(RATIOS)
    ax.errorbar(x, shift["mean"], yerr=shift["std"].fillna(0.0), marker="o",
                markersize=4.8, linewidth=1.9, color=PALETTE["direct"],
                ecolor=PALETTE["annotation"], elinewidth=1.0, capsize=3,
                label="Mean ± seed SD")
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=1.0)
    ax.axvline(1.0, color=PALETTE["annotation"], linestyle="--", linewidth=0.8, alpha=0.55)
    ax.set_xticks(x, RATIOS)
    ax.set_xlabel("Underprediction:overprediction penalty ratio")
    ax.set_ylabel(r"Median shift $\Delta_{\tau}$ (MWh)")
    style_axes(ax)
    add_panel_label(ax, "(b)")
    ax.legend(loc="best", fontsize=9.0)

    save_figure(fig, FIGURE_DIR / "cs_dfpool_mechanism")
    plt.close(fig)


def component_summary() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        gate3 = pd.read_csv(PREDICTION_DIR / "gate3_decisions_all_seeds.csv", parse_dates=["timestamp"])
        gate3 = gate3[gate3["seed"].eq(seed)].sort_values("timestamp").reset_index(drop=True)
        main = pd.read_csv(PREDICTION_DIR / f"notrust_cs_dfpool_seed{seed}_test.csv", parse_dates=["timestamp"])
        main = main.sort_values("timestamp").reset_index(drop=True)
        pool = pd.read_csv(PREDICTION_DIR / f"notrust_dfpool_seed{seed}_test.csv", parse_dates=["timestamp"])
        pool = pool.sort_values("timestamp").reset_index(drop=True)
        if not gate3["timestamp"].equals(main["timestamp"]):
            raise AssertionError(f"Timestamp mismatch for seed {seed} between Gate 3 and CS--DF-Pool")
        if not gate3["timestamp"].equals(pool["timestamp"]):
            raise AssertionError(f"Timestamp mismatch for seed {seed} between Gate 3 and DF-Pool")
        actual = gate3["actual_wind_generation_used_MWh"].to_numpy(float)
        price = gate3["rrp_AUD_per_MWh"].to_numpy(float)
        forecasts = {
            "CS--DF-Pool": main["forecast_2_1"].to_numpy(float),
            "CostSensitive": gate3["CostSensitive"].to_numpy(float),
            "DF-Pool": pool["q50"].to_numpy(float),
            "Adaptive CQR--TCN": gate3["AdaptiveCQR_TCN"].to_numpy(float),
        }
        for method, forecast in forecasts.items():
            values = asymmetric_exposure_loss(actual, forecast, price, 2, 1, scheme="abs_floor_1")
            rows.append({
                "seed": seed,
                "method": method,
                "under": float(np.sum(values["under_component_AUD_equivalent"])),
                "over": float(np.sum(values["over_component_AUD_equivalent"])),
            })
    frame = pd.DataFrame(rows)
    frame["total"] = frame["under"] + frame["over"]
    return frame


def plot_loss_decomposition() -> None:
    frame = component_summary()
    order = ["CS--DF-Pool", "CostSensitive", "DF-Pool", "Adaptive CQR--TCN"]
    mean = frame.groupby("method", as_index=False)[["under", "over", "total"]].mean()
    mean["method"] = pd.Categorical(mean["method"], order, ordered=True)
    mean = mean.sort_values("method")
    for column in ["under", "over", "total"]:
        mean[column] = mean[column] / 1e6

    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.45), constrained_layout=True)

    ax = axes[0]
    y = np.arange(len(order))
    under = mean["under"].to_numpy()
    over = mean["over"].to_numpy()
    ax.barh(y, under, height=0.56, color=PALETTE["direct"], edgecolor="black",
            linewidth=0.75, label="Underprediction component (2×)")
    ax.barh(y, over, left=under, height=0.56, color=PALETTE["conditional"], edgecolor="black",
            linewidth=0.75, label="Overprediction component (1×)")
    for yi, total in zip(y, mean["total"]):
        ax.text(total + 0.10, yi, f"{total:.2f}", va="center", ha="left",
                fontsize=9.0, fontweight="bold", color=PALETTE["annotation"], zorder=20)
    ax.set_yticks(y, ["CS–DF-Pool", "Cost-sensitive CQR–TCN", "DF-Pool + rolling CQR", "Adaptive CQR–TCN"])
    ax.invert_yaxis()
    ax.set_xlabel("Cumulative price-weighted loss contribution (million AUD)")
    ax.set_xlim(0, float((mean["total"].max() + 1.6)))
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), fontsize=9.0,
              borderaxespad=0.0)

    ax = axes[1]
    reference = mean[mean["method"].eq("CostSensitive")].iloc[0]
    compare_order = ["CS--DF-Pool", "DF-Pool", "Adaptive CQR--TCN"]
    compare = mean[mean["method"].isin(compare_order)].copy()
    compare["method"] = pd.Categorical(compare["method"], compare_order, ordered=True)
    compare = compare.sort_values("method")
    under_reduction = reference["under"] - compare["under"]
    over_reduction = reference["over"] - compare["over"]
    x = np.arange(len(compare))
    width = 0.34
    bars1 = ax.bar(x - width / 2, under_reduction, width, color=PALETTE["direct"],
                   edgecolor="black", linewidth=0.75, label="Underprediction")
    bars2 = ax.bar(x + width / 2, over_reduction, width, color=PALETTE["conditional"],
                   edgecolor="black", linewidth=0.75, label="Overprediction")
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=1.0)
    for bars in [bars1, bars2]:
        for bar in bars:
            value = bar.get_height()
            offset = 0.10 if value >= 0 else -0.10
            va = "bottom" if value >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.2f}",
                    ha="center", va=va, fontsize=9.0, fontweight="bold",
                    color=PALETTE["annotation"], zorder=20)
    ax.set_xticks(x, ["CS–DF-Pool", "DF-Pool +\nrolling CQR", "Adaptive CQR–TCN"], rotation=18, ha="right")
    ax.set_ylabel("Reduction vs cost-sensitive CQR–TCN\n(million AUD)")
    ax.set_ylim(float(min(under_reduction.min(), over_reduction.min()) - 0.8),
                float(max(under_reduction.max(), over_reduction.max()) + 0.8))
    style_axes(ax)
    add_panel_label(ax, "(b)")
    ax.legend(loc="upper left", fontsize=9.0)

    save_figure(fig, FIGURE_DIR / "loss_direction_decomposition")
    plt.close(fig)


def daily_exposure_frame() -> pd.DataFrame:
    main = pd.read_csv(LOSS_DIR / "notrust_main_daily_losses.csv", parse_dates=["date"])
    main = main[main["penalty_ratio"].eq("2:1")].copy()
    cost = pd.read_csv(LOSS_DIR / "gate3_daily_losses.csv", parse_dates=["date"])
    cost = cost[(cost["penalty_ratio"].eq("2:1")) & cost["method"].eq("CostSensitive")]
    cost = cost[["seed", "date", "daily_loss_AUD_equivalent"]].rename(
        columns={"daily_loss_AUD_equivalent": "cost_loss"}
    )
    decisions = pd.read_csv(PREDICTION_DIR / "gate3_decisions_all_seeds.csv", parse_dates=["timestamp"])
    decisions["date"] = decisions["timestamp"].dt.floor("D")
    exposure = decisions.groupby(["seed", "date"], as_index=False).agg(
        mean_abs_rrp=("rrp_AUD_per_MWh", lambda values: float(np.abs(values).mean()))
    )
    frame = main.merge(cost, on=["seed", "date"], validate="one_to_one").merge(
        exposure, on=["seed", "date"], validate="one_to_one"
    )
    frame["improvement"] = frame["cost_loss"] - frame["daily_loss_AUD_equivalent"]
    return frame.sort_values(["seed", "date"]).reset_index(drop=True)


def plot_price_exposure() -> None:
    frame = daily_exposure_frame()
    apply_paper_style(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.45), constrained_layout=True)

    ax = axes[0]
    # Aggregate seeds on the same calendar day before binning by price
    # exposure. This keeps the descriptive panel readable and avoids showing
    # initialization-specific traces as if they were independent evidence.
    daily = frame.groupby("date", as_index=False).agg(
        mean_abs_rrp=("mean_abs_rrp", "mean"),
        improvement=("improvement", "mean"),
    )
    daily["price_bin"] = pd.qcut(daily["mean_abs_rrp"], q=10, duplicates="drop")
    binned = daily.groupby("price_bin", observed=True).agg(
        price_mean=("mean_abs_rrp", "mean"),
        improvement_mean=("improvement", "mean"),
        improvement_sd=("improvement", "std"),
    ).reset_index(drop=True)
    ax.errorbar(binned["price_mean"], binned["improvement_mean"] / 1e3,
                yerr=binned["improvement_sd"].fillna(0.0) / 1e3,
                fmt="o-", color=PALETTE["direct"], markersize=4.0,
                linewidth=1.6, capsize=3, ecolor=PALETTE["annotation"],
                elinewidth=0.9, label="Daily-bin mean ± SD")
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle=":", linewidth=1.0)
    ax.set_xlabel(r"Daily mean $|\mathrm{RRP}|$ (AUD/MWh)")
    ax.set_ylabel("Daily improvement (thousand AUD)\n[symmetric-log scale]")
    ax.set_yscale("symlog", linthresh=10.0, linscale=0.9, base=10)
    style_axes(ax)
    add_panel_label(ax, "(a)")
    ax.legend(loc="upper left", fontsize=9.0)

    ax = axes[1]
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    cumulative = []
    for seed in SEEDS:
        view = frame[frame["seed"].eq(seed)].set_index("date").reindex(dates)
        values = view["improvement"].to_numpy(float).cumsum() / 1e6
        cumulative.append(values)
    cumulative = np.vstack(cumulative)
    mean = cumulative.mean(axis=0)
    sd = cumulative.std(axis=0, ddof=1)
    ax.fill_between(dates, mean - sd, mean + sd, color=PALETTE["direct"], alpha=0.14,
                    label="Mean ± seed SD")
    ax.plot(dates, mean, color=PALETTE["annotation"], linewidth=2.0, label="Mean")
    event_date = daily.loc[daily["mean_abs_rrp"].idxmax(), "date"]
    ax.axvline(event_date, color=PALETTE["risk"], linestyle="--", linewidth=1.0,
               label="Largest-price event")
    ax.set_ylabel("Cumulative improvement\n(million AUD)")
    ax.set_xlabel("Test date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    style_axes(ax)
    add_panel_label(ax, "(b)")
    ax.legend(loc="upper left", fontsize=9.0)

    save_figure(fig, FIGURE_DIR / "price_exposure_analysis")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_mechanism()
    plot_loss_decomposition()
    plot_price_exposure()
    for name in ["cs_dfpool_mechanism", "loss_direction_decomposition", "price_exposure_analysis"]:
        print(f"Saved {FIGURE_DIR / (name + '.pdf')}")


if __name__ == "__main__":
    main()
