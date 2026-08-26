#!/usr/bin/env python3
"""Run Gate 3 economic evaluation for the frozen Adaptive CQR-TCN output."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from cs_df_pool.baselines.gate3_baselines import build_decision_forecasts
from cs_df_pool.economics.losses import PRICE_SCHEMES, asymmetric_exposure_loss


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"
PREDICTION_DIR = ROOT / "results" / "predictions"
RESULTS_DIR = ROOT / "results"
LOSS_DIR = RESULTS_DIR / "economic_losses"
TABLE_DIR = RESULTS_DIR / "tables"
REPRO_DIR = RESULTS_DIR / "reproducibility"

TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
SEEDS = [17, 23, 31]
RATIOS: List[Tuple[int, int]] = [(1, 1), (2, 1), (3, 1), (1, 2), (1, 3)]
PRIMARY = "AdaptiveCQR_TCN"
METHODS = [PRIMARY, "Persistence", "FixedBias", "PriceThreshold", "CostSensitive", "InterpolatedDecisionQuantile"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_market_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    data["wind_lagged_MWh"] = data["wind_generation_MWh"].shift(1)
    data["rrp_lagged_AUD_per_MWh"] = data["rrp_AUD_per_MWh"].shift(1)
    test = data[data["timestamp"] >= VAL_END].copy()
    if test["wind_lagged_MWh"].isna().any() or test["rrp_lagged_AUD_per_MWh"].isna().any():
        raise AssertionError("The first test forecast must have a valid t-1 observation")
    return data


def load_seed_test(data: pd.DataFrame, seed: int) -> pd.DataFrame:
    prediction_path = PREDICTION_DIR / f"adaptive_tcn_seed{seed}_test.csv"
    pred = pd.read_csv(prediction_path, parse_dates=["timestamp"])
    market_columns = ["timestamp", "wind_generation_MWh", "rrp_AUD_per_MWh",
                      "wind_lagged_MWh", "rrp_lagged_AUD_per_MWh"]
    market = data[market_columns]
    prediction_actual = pred["actual_wind_generation_MWh"].to_numpy(dtype=float) if "actual_wind_generation_MWh" in pred.columns else None
    merged = pred.drop(columns=["actual_wind_generation_MWh"], errors="ignore").merge(
        market, on="timestamp", how="left", validate="one_to_one"
    )
    if merged[market_columns[1:]].isna().any().any():
        raise AssertionError(f"Market join failed for seed {seed}")
    if prediction_actual is not None and not np.allclose(
        prediction_actual, merged["wind_generation_MWh"].to_numpy(dtype=float), atol=1e-6
    ):
        raise AssertionError(f"Prediction actuals do not match frozen market data for seed {seed}")
    merged["actual_wind_generation_raw_MWh"] = merged["wind_generation_MWh"]
    merged["actual_wind_generation_used_MWh"] = np.maximum(merged["wind_generation_MWh"], 0.0)
    return merged.sort_values("timestamp").reset_index(drop=True)


def load_validation_q50(data: pd.DataFrame, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    forecast = pd.read_csv(PREDICTION_DIR / "baseline_forecasts.csv", parse_dates=["timestamp"])
    val = forecast[forecast["split"].eq("validation")].sort_values("timestamp")
    column = f"tcn_seed{seed}_q50"
    if column not in val.columns:
        raise KeyError(f"Missing validation forecast column: {column}")
    market_val = data[(data["timestamp"] >= TRAIN_END) & (data["timestamp"] < VAL_END)].sort_values("timestamp")
    if len(val) != len(market_val) or not val["timestamp"].equals(market_val["timestamp"].reset_index(drop=True)):
        raise AssertionError("Validation forecast timestamps do not match the frozen validation partition")
    actual = np.maximum(market_val["wind_generation_MWh"].to_numpy(dtype=np.float64), 0.0)
    q50 = val[column].to_numpy(dtype=np.float64)
    return actual, q50


def add_ratio_label(frame: pd.DataFrame) -> pd.DataFrame:
    frame["penalty_ratio"] = frame["under_penalty"].astype(str) + ":" + frame["over_penalty"].astype(str)
    return frame


def build_price_sensitivity(decision_frames: Dict[int, pd.DataFrame], train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main_ratio = (2, 1)
    for scheme in PRICE_SCHEMES:
        for seed, decisions in decision_frames.items():
            actual = decisions["actual_wind_generation_used_MWh"].to_numpy(dtype=np.float64)
            price = decisions["rrp_AUD_per_MWh"].to_numpy(dtype=np.float64)
            dates = decisions["timestamp"].dt.floor("D")
            for method in METHODS:
                forecast = decisions[method].to_numpy(dtype=np.float64)
                values = asymmetric_exposure_loss(actual, forecast, price, *main_ratio, scheme=scheme)
                daily = pd.DataFrame({"date": dates, "loss": values["loss_AUD_equivalent"]}).groupby("date")["loss"].sum()
                rows.append({"price_weight_scheme": scheme, "seed": seed, "method": method,
                             "under_penalty": main_ratio[0], "over_penalty": main_ratio[1],
                             "TEL_AUD_equivalent": float(values["loss_AUD_equivalent"].sum()),
                             "mean_daily_loss_AUD_equivalent": float(daily.mean()),
                             "negative_loss_intervals": int((values["loss_AUD_equivalent"] < -1e-10).sum())})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["price_weight_scheme", "method", "under_penalty", "over_penalty"]).agg(
        TEL_mean_AUD_equivalent=("TEL_AUD_equivalent", "mean"),
        TEL_sd_AUD_equivalent=("TEL_AUD_equivalent", "std"),
        mean_daily_loss_mean_AUD_equivalent=("mean_daily_loss_AUD_equivalent", "mean"),
        mean_daily_loss_sd_AUD_equivalent=("mean_daily_loss_AUD_equivalent", "std"),
        n_seeds=("seed", "nunique"),
        negative_loss_intervals_max=("negative_loss_intervals", "max"),
    ).reset_index()
    return summary


def main() -> None:
    for directory in [LOSS_DIR, TABLE_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    data = load_market_data()
    train = data[data["timestamp"] < TRAIN_END].copy()
    validation = data[(data["timestamp"] >= TRAIN_END) & (data["timestamp"] < VAL_END)].copy()
    train_price_q99_abs = float(np.quantile(np.abs(train["rrp_AUD_per_MWh"].to_numpy(dtype=float)), 0.99))
    decision_frames: Dict[int, pd.DataFrame] = {}
    loss_rows: List[pd.DataFrame] = []
    parameter_rows: List[Dict[str, object]] = []
    for seed in SEEDS:
        test = load_seed_test(data, seed)
        val_actual, val_q50 = load_validation_q50(data, seed)
        forecasts_by_ratio: Dict[str, Dict[str, np.ndarray]] = {}
        for under_penalty, over_penalty in RATIOS:
            forecasts_by_ratio[f"{under_penalty}:{over_penalty}"] = build_decision_forecasts(
                test, val_actual, val_q50, train, under_penalty, over_penalty
            )
        main_forecasts = forecasts_by_ratio["2:1"]
        decisions = test[["timestamp", "wind_generation_MWh", "rrp_AUD_per_MWh",
                          "wind_lagged_MWh", "rrp_lagged_AUD_per_MWh",
                          "actual_wind_generation_raw_MWh", "actual_wind_generation_used_MWh",
                          "q10", "q50", "q90", "margin_MWh"]].copy()
        for method, values in main_forecasts.items():
            decisions[method] = values
        decisions["seed"] = seed
        decision_frames[seed] = decisions
        # Save the decision-time forecasts once; economic losses are stored long-form below.
        parameter_rows.append({"seed": seed, "fixed_bias_MWh": float(np.mean(val_actual - val_q50)),
                               "validation_targets": int(len(val_actual)),
                               "train_price_q33_AUD_per_MWh": float(np.quantile(train["rrp_AUD_per_MWh"], 1 / 3)),
                               "train_price_q67_AUD_per_MWh": float(np.quantile(train["rrp_AUD_per_MWh"], 2 / 3)),
                               "train_wind_q99_MWh": float(np.quantile(np.maximum(train["wind_generation_MWh"], 0), 0.99)),
                               "price_threshold_delta_MWh": float(0.05 * np.quantile(np.maximum(train["wind_generation_MWh"], 0), 0.99))})
        actual = decisions["actual_wind_generation_used_MWh"].to_numpy(dtype=np.float64)
        price = decisions["rrp_AUD_per_MWh"].to_numpy(dtype=np.float64)
        dates = decisions["timestamp"].dt.floor("D")
        for under_penalty, over_penalty in RATIOS:
            ratio_label = f"{under_penalty}:{over_penalty}"
            forecasts = forecasts_by_ratio[ratio_label]
            for method in METHODS:
                values = asymmetric_exposure_loss(actual, forecasts[method], price,
                                                   under_penalty, over_penalty, scheme="abs_floor_1")
                frame = pd.DataFrame({
                    "timestamp": decisions["timestamp"], "date": dates, "seed": seed,
                    "method": method, "under_penalty": under_penalty, "over_penalty": over_penalty,
                    "penalty_ratio": ratio_label,
                    "price_actual_AUD_per_MWh": price,
                    "price_weight_AUD_per_MWh": values["price_weight"],
                    "actual_wind_generation_raw_MWh": decisions["actual_wind_generation_raw_MWh"],
                    "actual_wind_generation_used_MWh": actual,
                    "forecast_MWh": forecasts[method],
                    "under_error_MWh": values["under_error_MWh"],
                    "over_error_MWh": values["over_error_MWh"],
                    "under_component_AUD_equivalent": values["under_component_AUD_equivalent"],
                    "over_component_AUD_equivalent": values["over_component_AUD_equivalent"],
                    "loss_AUD_equivalent": values["loss_AUD_equivalent"],
                    "price_weight_scheme": "abs_floor_1",
                })
                loss_rows.append(frame)

    decisions_all = pd.concat(decision_frames.values(), ignore_index=True)
    decisions_all.to_csv(PREDICTION_DIR / "gate3_decisions_all_seeds.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(TABLE_DIR / "gate3_validation_parameters.csv", index=False)
    losses = pd.concat(loss_rows, ignore_index=True)
    losses.to_csv(LOSS_DIR / "gate3_interval_losses.csv", index=False)
    daily = losses.groupby(["seed", "method", "under_penalty", "over_penalty", "penalty_ratio", "date"], as_index=False)["loss_AUD_equivalent"].sum()
    daily = daily.rename(columns={"loss_AUD_equivalent": "daily_loss_AUD_equivalent"})
    daily.to_csv(LOSS_DIR / "gate3_daily_losses.csv", index=False)
    seed_summary = daily.groupby(["seed", "method", "under_penalty", "over_penalty", "penalty_ratio"]).agg(
        TEL_AUD_equivalent=("daily_loss_AUD_equivalent", "sum"),
        mean_daily_loss_AUD_equivalent=("daily_loss_AUD_equivalent", "mean"),
        median_daily_loss_AUD_equivalent=("daily_loss_AUD_equivalent", "median"),
        n_days=("date", "nunique"),
    ).reset_index()
    references = seed_summary[seed_summary["method"].eq(PRIMARY)][["seed", "under_penalty", "over_penalty", "TEL_AUD_equivalent"]].rename(
        columns={"TEL_AUD_equivalent": "primary_TEL_AUD_equivalent"}
    )
    seed_summary = seed_summary.merge(references, on=["seed", "under_penalty", "over_penalty"], how="left", validate="many_to_one")
    seed_summary["EVC_pct_vs_primary"] = 100.0 * (1.0 - seed_summary["TEL_AUD_equivalent"] / seed_summary["primary_TEL_AUD_equivalent"])
    seed_summary.to_csv(TABLE_DIR / "economic_baselines_by_seed.csv", index=False)
    summary = seed_summary.groupby(["method", "under_penalty", "over_penalty", "penalty_ratio"]).agg(
        TEL_mean_AUD_equivalent=("TEL_AUD_equivalent", "mean"),
        TEL_sd_AUD_equivalent=("TEL_AUD_equivalent", "std"),
        mean_daily_loss_mean_AUD_equivalent=("mean_daily_loss_AUD_equivalent", "mean"),
        mean_daily_loss_sd_AUD_equivalent=("mean_daily_loss_AUD_equivalent", "std"),
        median_daily_loss_mean_AUD_equivalent=("median_daily_loss_AUD_equivalent", "mean"),
        EVC_mean_pct_vs_primary=("EVC_pct_vs_primary", "mean"),
        EVC_sd_pct_vs_primary=("EVC_pct_vs_primary", "std"),
        n_seeds=("seed", "nunique"),
        n_days=("n_days", "mean"),
    ).reset_index()
    summary["method"] = pd.Categorical(summary["method"], categories=METHODS, ordered=True)
    summary = summary.sort_values(["under_penalty", "over_penalty", "method"]).reset_index(drop=True)
    summary.to_csv(TABLE_DIR / "economic_baselines.csv", index=False)

    sensitivity = build_price_sensitivity(decision_frames, train)
    sensitivity.to_csv(TABLE_DIR / "price_sensitivity.csv", index=False)

    # Hand-recomputable audit rows for seed 17 at the main 2:1 ratio.
    audit_decisions = decision_frames[17]
    price = audit_decisions["rrp_AUD_per_MWh"].to_numpy(dtype=float)
    actual = audit_decisions["actual_wind_generation_used_MWh"].to_numpy(dtype=float)
    candidates = [int(np.argmin(price)), int(np.argmax(np.abs(price))), int(np.argmax(actual)), len(audit_decisions) // 2]
    candidates = list(dict.fromkeys(candidates))
    audit_rows = []
    for idx in candidates:
        forecast = float(audit_decisions.iloc[idx][PRIMARY])
        values = asymmetric_exposure_loss(np.array([actual[idx]]), np.array([forecast]), np.array([price[idx]]), 2, 1)
        hand = max(abs(float(price[idx])), 1.0) * (2 * max(actual[idx] - forecast, 0.0) + max(forecast - actual[idx], 0.0))
        audit_rows.append({"seed": 17, "timestamp": audit_decisions.iloc[idx]["timestamp"],
                           "price_actual_AUD_per_MWh": price[idx], "actual_used_MWh": actual[idx],
                           "forecast_MWh": forecast, "under_error_MWh": values["under_error_MWh"][0],
                           "over_error_MWh": values["over_error_MWh"][0],
                           "code_loss_AUD_equivalent": values["loss_AUD_equivalent"][0],
                           "hand_recomputed_loss_AUD_equivalent": hand,
                           "absolute_difference": abs(values["loss_AUD_equivalent"][0] - hand),
                           "check_passed": bool(abs(values["loss_AUD_equivalent"][0] - hand) < 1e-8)})
    pd.DataFrame(audit_rows).to_csv(RESULTS_DIR / "economic_audit_sample.csv", index=False)

    # Extreme/negative-price checks at the main ratio, with non-negative loss assertions.
    threshold = train_price_q99_abs
    extreme_rows = []
    for seed, decisions in decision_frames.items():
        actual = decisions["actual_wind_generation_used_MWh"].to_numpy(dtype=float)
        price = decisions["rrp_AUD_per_MWh"].to_numpy(dtype=float)
        subsets = {
            "all_test": np.ones(len(decisions), dtype=bool),
            "negative_price": price < 0,
            "zero_price": price == 0,
            "extreme_abs_price_train_q99": np.abs(price) >= threshold,
        }
        for subset_name, mask in subsets.items():
            for method in METHODS:
                values = asymmetric_exposure_loss(actual[mask], decisions.loc[mask, method].to_numpy(dtype=float), price[mask], 2, 1)
                extreme_rows.append({"seed": seed, "subset": subset_name, "method": method,
                                     "n_intervals": int(mask.sum()),
                                     "price_min_AUD_per_MWh": float(price[mask].min()) if mask.any() else np.nan,
                                     "price_max_AUD_per_MWh": float(price[mask].max()) if mask.any() else np.nan,
                                     "TEL_AUD_equivalent": float(values["loss_AUD_equivalent"].sum()),
                                     "mean_interval_loss_AUD_equivalent": float(values["loss_AUD_equivalent"].mean()) if mask.any() else np.nan,
                                     "minimum_interval_loss_AUD_equivalent": float(values["loss_AUD_equivalent"].min()) if mask.any() else np.nan,
                                     "all_losses_nonnegative": bool((values["loss_AUD_equivalent"] >= -1e-10).all())})
    pd.DataFrame(extreme_rows).to_csv(TABLE_DIR / "extreme_price_checks.csv", index=False)

    manifest = {
        "gate": "Gate 3",
        "data_path": str(DATA_PATH),
        "data_sha256": _sha256(DATA_PATH),
        "train_end_exclusive": str(TRAIN_END),
        "validation_end_exclusive": str(VAL_END),
        "primary_forecast": PRIMARY,
        "seeds": SEEDS,
        "methods": METHODS,
        "penalty_ratios_under_to_over": [list(ratio) for ratio in RATIOS],
        "main_penalty_ratio": [2, 1],
        "primary_price_weight": PRICE_SCHEMES["abs_floor_1"],
        "alternative_price_weights": PRICE_SCHEMES,
        "future_price_used_only_for_ex_post_loss": True,
        "future_price_used_in_decision_rules": False,
        "decision_inputs": ["Adaptive CQR q10/q50/q90", "lagged wind", "lagged RRP"],
        "actual_wind_policy": "clip below zero for physical economic quantity; preserve raw value for audit",
        "extreme_price_threshold_AUD_per_MWh": threshold,
        "outputs": [
            "results/economic_losses/gate3_interval_losses.csv",
            "results/economic_losses/gate3_daily_losses.csv",
            "results/tables/economic_baselines.csv",
            "results/tables/price_sensitivity.csv",
            "results/tables/extreme_price_checks.csv",
            "results/economic_audit_sample.csv",
        ],
    }
    (REPRO_DIR / "gate3_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Gate 3 economic evaluation completed")
    print(summary[summary["penalty_ratio"].eq("2:1")][["method", "TEL_mean_AUD_equivalent", "mean_daily_loss_mean_AUD_equivalent", "EVC_mean_pct_vs_primary"]].to_string(index=False))


if __name__ == "__main__":
    main()
