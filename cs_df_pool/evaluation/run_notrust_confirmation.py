#!/usr/bin/env python3
"""Confirm the unconstrained CostSensitive--DF-Pool mainline.

This script reuses the frozen Gate 2 prediction files and fits the simplex
pool only on the validation-tune partition.  It evaluates the predeclared
five penalty ratios and the Gate 5 regime slices without changing the
backbone models or reading future prices during prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from cs_df_pool.decision.df_pool import economic_loss, metrics, nonconformity, pool_quantiles, rolling_cqr
from cs_df_pool.evaluation.workflow_utils import (
    FIXED_WINDOW, NOMINAL, PREDICTION_DIR, RATIOS, SEEDS,
    TABLE_DIR, LOSS_DIR, REPRO_DIR, FILE_TAGS, POOL_MODELS, RAW_QUANTILE_COLUMNS,
    fit_weights, load_components, load_market,
    shifted_interval, paired_stats, holm_adjust,
)


MAIN = "CS_DFPool_unconstrained"
COST = "CostSensitive"
DFPOOL = "DFPool_CausalCQR"
ADAPTIVE = "AdaptiveCQR_TCN"
TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
BLOCK_LENGTHS = (3, 7, 14)


def quantile_crossing_diagnostics() -> pd.DataFrame:
    """Summarize crossings before and after the common non-crossing correction."""
    rows: List[Dict[str, object]] = []
    for model in POOL_MODELS:
        tag = FILE_TAGS[model]
        for seed in SEEDS:
            for split in ("validation", "test"):
                path = PREDICTION_DIR / f"{tag}_seed{seed}_{split}.csv"
                frame = pd.read_csv(path)
                raw = frame[RAW_QUANTILE_COLUMNS].to_numpy(float)
                lower = raw[:, 0] > raw[:, 1]
                upper = raw[:, 1] > raw[:, 2]
                crossing = lower | upper
                corrected = np.maximum.accumulate(raw, axis=1)
                rows.append({
                    "model": model, "seed": seed, "split": split,
                    "n_predictions": len(raw),
                    "n_crossing_triplets_before_correction": int(crossing.sum()),
                    "crossing_rate_before_correction": float(crossing.mean()),
                    "max_crossing_magnitude_MWh": float(max(
                        np.maximum(raw[:, 0] - raw[:, 1], 0.0).max(),
                        np.maximum(raw[:, 1] - raw[:, 2], 0.0).max(),
                    )),
                    "n_crossing_triplets_after_correction": int((
                        (corrected[:, 0] > corrected[:, 1]) |
                        (corrected[:, 1] > corrected[:, 2])
                    ).sum()),
                    "correction": "cumulative maximum across q0.1, q0.5, q0.9",
                })
    return pd.DataFrame(rows)


def date_block_ci(values: np.ndarray, block_length: int = 7,
                  repetitions: int = 5000, seed: int = 20260822) -> Tuple[float, float]:
    """Seven-day circular block bootstrap used by the Gate A audit."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    block_count = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(repetitions, block_count))
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = indices.reshape(repetitions, -1)[:, :n]
    return tuple(np.quantile(values[samples].mean(axis=1), [0.025, 0.975]))


def build_seed(seed: int, market: pd.DataFrame) -> Dict[str, object]:
    val_market = market[(market["timestamp"] >= TRAIN_END) & (market["timestamp"] < VAL_END)].reset_index(drop=True)
    test_market = market[market["timestamp"] >= VAL_END].reset_index(drop=True)
    y_val = np.maximum(val_market["wind_generation_MWh"].to_numpy(float), 0.0)
    price_val = val_market["rrp_AUD_per_MWh"].to_numpy(float)
    y_test = np.maximum(test_market["wind_generation_MWh"].to_numpy(float), 0.0)
    price_test = test_market["rrp_AUD_per_MWh"].to_numpy(float)
    _, components_val = load_components(seed, "validation")
    _, components_test = load_components(seed, "test")
    tcn_val = pd.read_csv(PREDICTION_DIR / f"tcn_seed{seed}_validation.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    tune_size = int(round(0.70 * len(y_val)))

    fit = fit_weights(
        components_val[:tune_size], y_val[:tune_size], price_val[:tune_size],
        economic_coef=1.0, pinball_coef=0.20, trust_coef=0.0, trust_radius=None,
    )
    weights = np.asarray(fit["weights"], dtype=float)
    pool_val = pool_quantiles(components_val, weights)
    pool_test = pool_quantiles(components_test, weights)
    initial_scores = nonconformity(y_val[:tune_size], pool_val[:tune_size])
    val_calibrated, _ = rolling_cqr(pool_val[tune_size:], y_val[tune_size:], initial_scores, FIXED_WINDOW, NOMINAL)
    cal_scores = nonconformity(y_val[tune_size:], pool_val[tune_size:])
    test_calibrated, _ = rolling_cqr(pool_test, y_test, cal_scores, FIXED_WINDOW, NOMINAL)
    tcn_q50_val = tcn_val["q50_raw"].to_numpy(float)

    intervals: Dict[str, np.ndarray] = {}
    economic_rows: List[Dict[str, object]] = []
    dfpool_economic_rows: List[Dict[str, object]] = []
    daily_rows: List[Dict[str, object]] = []
    dfpool_daily_rows: List[Dict[str, object]] = []
    metrics_rows: List[Dict[str, object]] = []
    dfpool_metrics = metrics(y_test, test_calibrated)
    metrics_rows.append({"method": DFPOOL, "split": "test", "seed": seed, **dfpool_metrics})
    for under, over in RATIOS:
        ratio = f"{under}:{over}"
        tau = under / (under + over)
        delta = float(np.quantile(y_val[:tune_size] - tcn_q50_val[:tune_size], tau))
        interval = shifted_interval(test_calibrated, delta)
        intervals[ratio] = interval
        losses = economic_loss(y_test, interval[:, 1], price_test, under, over)
        dfpool_losses = economic_loss(y_test, test_calibrated[:, 1], price_test, under, over)
        daily = pd.DataFrame({"date": test_market["timestamp"].dt.floor("D"), "loss": losses}).groupby("date")["loss"].sum()
        dfpool_daily = pd.DataFrame({"date": test_market["timestamp"].dt.floor("D"), "loss": dfpool_losses}).groupby("date")["loss"].sum()
        economic_rows.append({
            "seed": seed, "method": MAIN, "penalty_ratio": ratio,
            "under_penalty": under, "over_penalty": over, "delta_MWh": delta,
            "TEL_AUD_equivalent": float(losses.sum()), "mean_daily_loss_AUD_equivalent": float(daily.mean()),
            "median_daily_loss_AUD_equivalent": float(daily.median()), "n_days": int(daily.size),
        })
        dfpool_economic_rows.append({
            "seed": seed, "method": DFPOOL, "penalty_ratio": ratio,
            "under_penalty": under, "over_penalty": over,
            "TEL_AUD_equivalent": float(dfpool_losses.sum()),
            "mean_daily_loss_AUD_equivalent": float(dfpool_daily.mean()),
            "median_daily_loss_AUD_equivalent": float(dfpool_daily.median()),
            "n_days": int(dfpool_daily.size),
        })
        for date, loss in daily.items():
            daily_rows.append({"seed": seed, "method": MAIN, "date": date,
                               "penalty_ratio": ratio, "daily_loss_AUD_equivalent": float(loss)})
        for date, loss in dfpool_daily.items():
            dfpool_daily_rows.append({"seed": seed, "method": DFPOOL, "date": date,
                                      "penalty_ratio": ratio, "daily_loss_AUD_equivalent": float(loss)})
        if ratio == "2:1":
            values = metrics(y_test, interval)
            metrics_rows.append({"method": MAIN, "split": "test", "seed": seed, **values,
                                 "TEL_AUD_equivalent": float(losses.sum()), "delta_MWh": delta})

    pool_test_frame = pd.read_csv(PREDICTION_DIR / f"tcn_seed{seed}_test.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    pool_output = pool_test_frame[["timestamp", "actual_wind_generation_MWh"]].copy()
    pool_output["split"] = "test"
    pool_output["q10_raw"] = pool_test[:, 0]
    pool_output["q50_raw"] = pool_test[:, 1]
    pool_output["q90_raw"] = pool_test[:, 2]
    pool_output["q10"] = test_calibrated[:, 0]
    pool_output["q50"] = test_calibrated[:, 1]
    pool_output["q90"] = test_calibrated[:, 2]
    pool_output["margin_MWh"] = test_calibrated[:, 2] - pool_test[:, 2]
    pool_output["seed"] = seed
    pool_output.to_csv(PREDICTION_DIR / f"notrust_dfpool_seed{seed}_test.csv", index=False, float_format="%.10g")

    val_frame = pd.read_csv(PREDICTION_DIR / f"tcn_seed{seed}_validation.csv", parse_dates=["timestamp"]).sort_values("timestamp")
    val_output = val_frame[["timestamp", "actual_wind_generation_MWh"]].iloc[tune_size:].copy()
    val_output["split"] = "validation_calibration"
    val_output["q10"] = val_calibrated[:, 0]
    val_output["q50"] = val_calibrated[:, 1]
    val_output["q90"] = val_calibrated[:, 2]
    val_output["seed"] = seed
    val_output.to_csv(PREDICTION_DIR / f"notrust_dfpool_seed{seed}_validation.csv", index=False, float_format="%.10g")

    output = pool_test_frame[["timestamp", "actual_wind_generation_MWh"]].copy()
    output["split"] = "test"
    output["dfpool_q10"] = test_calibrated[:, 0]
    output["dfpool_q50"] = test_calibrated[:, 1]
    output["dfpool_q90"] = test_calibrated[:, 2]
    output["q10"] = intervals["2:1"][:, 0]
    output["q50"] = intervals["2:1"][:, 1]
    output["q90"] = intervals["2:1"][:, 2]
    output["seed"] = seed
    for under, over in RATIOS:
        output[f"forecast_{under}_{over}"] = intervals[f"{under}:{over}"][:, 1]
    output.to_csv(PREDICTION_DIR / f"notrust_cs_dfpool_seed{seed}_test.csv", index=False, float_format="%.10g")
    return {"economic": economic_rows, "dfpool_economic": dfpool_economic_rows,
            "daily": daily_rows, "dfpool_daily": dfpool_daily_rows,
            "metrics": metrics_rows,
            "weights": [{"seed": seed, "model_index": i, "weight": float(w)} for i, w in enumerate(weights)],
            "robust_interval": intervals["2:1"], "test_y": y_test, "test_price": price_test,
            "test_timestamps": test_market["timestamp"].to_numpy(),
            "pool_width": test_calibrated[:, 2] - test_calibrated[:, 0],
            "val_interval": val_calibrated, "fit": fit}


def main() -> None:
    market = load_market()
    crossing = quantile_crossing_diagnostics()
    crossing.to_csv(TABLE_DIR / "pool_candidate_quantile_crossing.csv", index=False)
    results = {seed: build_seed(seed, market) for seed in SEEDS}
    economic = pd.DataFrame([row for result in results.values() for row in result["economic"]])
    dfpool_economic = pd.DataFrame([row for result in results.values() for row in result["dfpool_economic"]])
    daily = pd.DataFrame([row for result in results.values() for row in result["daily"]])
    dfpool_daily = pd.DataFrame([row for result in results.values() for row in result["dfpool_daily"]])
    test_metrics = pd.DataFrame([row for result in results.values() for row in result["metrics"]])
    weights = pd.DataFrame([row for result in results.values() for row in result["weights"]])

    cost = pd.read_csv(TABLE_DIR / "economic_baselines_by_seed.csv")
    cost = cost[cost["method"].eq(COST)][["seed", "penalty_ratio", "TEL_AUD_equivalent"]].rename(columns={"TEL_AUD_equivalent": "cost_sensitive_TEL_AUD_equivalent"})
    economic = economic.merge(cost, on=["seed", "penalty_ratio"], how="left", validate="many_to_one")
    economic["EVC_pct_vs_cost_sensitive"] = 100.0 * (1.0 - economic["TEL_AUD_equivalent"] / economic["cost_sensitive_TEL_AUD_equivalent"])
    economic.to_csv(TABLE_DIR / "notrust_main_economic_by_seed.csv", index=False)
    dfpool_economic.to_csv(TABLE_DIR / "notrust_dfpool_economic_by_seed.csv", index=False)
    daily.to_csv(LOSS_DIR / "notrust_main_daily_losses.csv", index=False)
    dfpool_daily.to_csv(LOSS_DIR / "notrust_dfpool_daily_losses.csv", index=False)
    test_metrics.to_csv(TABLE_DIR / "notrust_main_metrics.csv", index=False)
    test_metrics[test_metrics["method"].eq(DFPOOL)].to_csv(TABLE_DIR / "notrust_dfpool_metrics.csv", index=False)
    weights.to_csv(TABLE_DIR / "notrust_main_weights.csv", index=False)

    main_results = economic.groupby(["method", "penalty_ratio"]).agg(
        TEL_mean_AUD_equivalent=("TEL_AUD_equivalent", "mean"),
        TEL_sd_AUD_equivalent=("TEL_AUD_equivalent", "std"),
        EVC_mean_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "mean"),
        EVC_sd_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "std"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    main_results.to_csv(TABLE_DIR / "main_results.csv", index=False)

    # Regime robustness for the new mainline at the primary ratio.
    train = market[market["timestamp"] < TRAIN_END]
    price_q33, price_q67 = np.quantile(train["rrp_AUD_per_MWh"], [1 / 3, 2 / 3])
    regime_rows: List[Dict[str, object]] = []
    for seed, result in results.items():
        y = result["test_y"]
        price = result["test_price"]
        ts = pd.DatetimeIndex(result["test_timestamps"])
        width = result["pool_width"]
        pool_val = result["val_interval"]
        width_q33, width_q67 = np.quantile(pool_val[:, 2] - pool_val[:, 0], [1 / 3, 2 / 3])
        masks = {
            "price_low": price <= price_q33,
            "price_mid": (price > price_q33) & (price < price_q67),
            "price_high": price >= price_q67,
            "uncertainty_low": width <= width_q33,
            "uncertainty_mid": (width > width_q33) & (width < width_q67),
            "uncertainty_high": width >= width_q67,
            "season_DJF": ts.month.isin([12, 1, 2]), "season_MAM": ts.month.isin([3, 4, 5]),
            "season_JJA": ts.month.isin([6, 7, 8]), "season_SON": ts.month.isin([9, 10, 11]),
            "negative_price": price < 0, "zero_price": price == 0,
            "extreme_abs_price_train_q99": np.abs(price) >= float(np.quantile(np.abs(train["rrp_AUD_per_MWh"]), 0.99)),
        }
        cost_decisions = pd.read_csv(PREDICTION_DIR / "gate3_decisions_all_seeds.csv", parse_dates=["timestamp"])
        cost_forecast = cost_decisions[cost_decisions["seed"].eq(seed)].sort_values("timestamp")["CostSensitive"].to_numpy(float)
        for regime, mask in masks.items():
            main_loss = economic_loss(y[mask], result["robust_interval"][mask, 1], price[mask], 2, 1).sum()
            cost_loss = economic_loss(y[mask], cost_forecast[mask], price[mask], 2, 1).sum()
            regime_rows.append({"seed": seed, "regime": regime, "method": MAIN,
                                "n_intervals": int(mask.sum()), "TEL_AUD_equivalent": float(main_loss),
                                "cost_sensitive_TEL_AUD_equivalent": float(cost_loss),
                                "EVC_pct_vs_cost_sensitive": float(100.0 * (1.0 - main_loss / cost_loss))})
    robustness = pd.DataFrame(regime_rows)
    robustness.to_csv(TABLE_DIR / "notrust_main_robustness.csv", index=False)
    robustness.groupby(["regime", "method"]).agg(
        TEL_mean_AUD_equivalent=("TEL_AUD_equivalent", "mean"), TEL_sd_AUD_equivalent=("TEL_AUD_equivalent", "std"),
        EVC_mean_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "mean"), EVC_sd_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "std"),
        n_seeds=("seed", "nunique"), n_intervals=("n_intervals", "mean"),
    ).reset_index().to_csv(TABLE_DIR / "notrust_main_robustness_summary.csv", index=False)

    gate3_daily = pd.read_csv(LOSS_DIR / "gate3_daily_losses.csv", parse_dates=["date"])
    stats_rows = []
    for ratio in [f"{u}:{o}" for u, o in RATIOS]:
        proposed = daily[daily["penalty_ratio"].eq(ratio)].groupby("date")["daily_loss_AUD_equivalent"].mean()
        reference = gate3_daily[(gate3_daily["penalty_ratio"].eq(ratio)) & gate3_daily["method"].eq(COST)].groupby("date")["daily_loss_AUD_equivalent"].mean()
        common = pd.concat([proposed.rename("proposed"), reference.rename("reference")], axis=1).dropna()
        row = paired_stats(common["proposed"].to_numpy(), common["reference"].to_numpy(), f"{MAIN} vs {COST}", ratio)
        improvement = common["reference"].to_numpy() - common["proposed"].to_numpy()
        row["block_bootstrap_95ci_low"], row["block_bootstrap_95ci_high"] = date_block_ci(improvement)
        row["n_calendar_days"] = row.pop("n_paired_days")
        row["n_seeds_averaged"] = len(SEEDS)
        stats_rows.append(row)
    statistical = pd.DataFrame(stats_rows)
    confirmatory = statistical["comparison"].eq(f"{MAIN} vs {COST}")
    statistical["inference_family"] = "confirmatory_five_penalty_ratios"
    statistical["holm_adjusted_p_value"] = np.nan
    statistical.loc[confirmatory, "holm_adjusted_p_value"] = holm_adjust(
        statistical.loc[confirmatory, "wilcoxon_p_value"].to_numpy()
    )
    statistical.to_csv(TABLE_DIR / "notrust_main_statistical_tests.csv", index=False)

    block_rows = []
    for ratio in [f"{u}:{o}" for u, o in RATIOS]:
        proposed = daily[daily["penalty_ratio"].eq(ratio)].groupby("date")["daily_loss_AUD_equivalent"].mean()
        reference = gate3_daily[(gate3_daily["penalty_ratio"].eq(ratio)) & gate3_daily["method"].eq(COST)].groupby("date")["daily_loss_AUD_equivalent"].mean()
        common = pd.concat([proposed.rename("proposed"), reference.rename("reference")], axis=1).dropna()
        improvement = common["reference"].to_numpy() - common["proposed"].to_numpy()
        for block_days in BLOCK_LENGTHS:
            low, high = date_block_ci(improvement, block_length=block_days)
            block_rows.append({
                "comparison": f"{MAIN} vs {COST}", "penalty_ratio": ratio,
                "block_length_days": block_days, "bootstrap_repetitions": 5000,
                "n_calendar_days": len(common),
                "mean_improvement_AUD": float(improvement.mean()),
                "block_bootstrap_95ci_low_AUD": low,
                "block_bootstrap_95ci_high_AUD": high,
                "primary_inference": True,
            })
    block_sensitivity = pd.DataFrame(block_rows)
    block_sensitivity.to_csv(TABLE_DIR / "notrust_block_bootstrap_sensitivity.csv", index=False)

    manifest = {
        "status": "final_mainline_confirmed",
        "canonical_config": "configs/main.yaml",
        "method": MAIN,
        "seeds": SEEDS, "ratios": [f"{u}:{o}" for u, o in RATIOS],
        "candidate_quantiles": "q10_raw/q50_raw/q90_raw followed by deterministic cumulative-maximum non-crossing correction",
        "fit_rule": "validation-tune simplex objective with economic_coef=1.0, pinball_coef=0.20, trust_coef=0.0, trust_radius=None",
        "test_prices_used_for_prediction": False,
        "outputs": ["results/tables/main_results.csv", "results/tables/notrust_main_economic_by_seed.csv",
                     "results/tables/notrust_main_metrics.csv", "results/tables/notrust_dfpool_metrics.csv",
                     "results/tables/notrust_dfpool_economic_by_seed.csv",
                     "results/tables/notrust_main_robustness_summary.csv",
                     "results/tables/notrust_main_statistical_tests.csv",
                     "results/tables/notrust_block_bootstrap_sensitivity.csv",
                     "results/tables/pool_candidate_quantile_crossing.csv",
                     "results/economic_losses/notrust_main_daily_losses.csv",
                     "results/economic_losses/notrust_dfpool_daily_losses.csv",
                     "results/predictions/notrust_dfpool_seed{17,23,31}_validation.csv",
                     "results/predictions/notrust_dfpool_seed{17,23,31}_test.csv"],
        "main_statistical_unit": "220 calendar days after equal-weight averaging across 3 seeds",
        "primary_inference": "circular block-bootstrap confidence intervals with 3-, 7-, and 14-day sensitivity; Wilcoxon-Holm is a secondary rank-based check",
    }
    (REPRO_DIR / "notrust_main_confirmation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Unconstrained CS--DF-Pool mainline confirmation completed")
    print(main_results.to_string(index=False))
    print("\nTest metrics")
    print(test_metrics[["seed", "MAE_MWh", "RMSE_MWh", "pinball_loss_MWh", "PICP", "PINAW_MWh", "TEL_AUD_equivalent"]].to_string(index=False))
    print("\nPaired statistics")
    print(statistical[["comparison", "penalty_ratio", "mean_improvement_AUD_equivalent", "holm_adjusted_p_value", "block_bootstrap_95ci_low", "block_bootstrap_95ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
