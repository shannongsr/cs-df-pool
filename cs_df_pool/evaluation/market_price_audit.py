#!/usr/bin/env python3
"""Audit the market-price layer of the frozen FVAI economic evaluation.

The script does not refit a model or use test prices for prediction.  It only
recomputes ex-post loss summaries from the frozen primary predictions and the
same-interval VIC regional reference prices.  The outputs document price-sign
regimes, the training-set extreme-price threshold, and the two predeclared
alternative price-weight specifications.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"
PREDICTIONS = ROOT / "results" / "predictions"
TABLES = ROOT / "results" / "tables"
REPRO = ROOT / "results" / "reproducibility"
TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
TEST_START = pd.Timestamp("2020-11-23 20:00:00")
SEEDS = (17, 23, 31)


def price_weight(price: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "abs_floor_1":
        return np.maximum(np.abs(price), 1.0)
    if scheme == "abs_floor_5":
        return np.maximum(np.abs(price), 5.0)
    if scheme == "positive_floor_0":
        return np.maximum(price, 0.0)
    raise ValueError(f"Unknown price scheme: {scheme}")


def exposure_loss(actual: np.ndarray, forecast: np.ndarray,
                  price: np.ndarray, scheme: str) -> np.ndarray:
    weight = price_weight(price, scheme)
    return weight * (2.0 * np.maximum(actual - forecast, 0.0)
                    + np.maximum(forecast - actual, 0.0))


def load_seed(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = pd.read_csv(
        PREDICTIONS / f"notrust_cs_dfpool_seed{seed}_test.csv",
        parse_dates=["timestamp"],
    ).sort_values("timestamp").reset_index(drop=True)
    baseline = pd.read_csv(
        PREDICTIONS / "gate3_decisions_all_seeds.csv",
        parse_dates=["timestamp"],
    )
    baseline = baseline[baseline["seed"].eq(seed)].sort_values("timestamp")
    baseline = baseline.reset_index(drop=True)
    if not main["timestamp"].equals(baseline["timestamp"]):
        raise AssertionError(f"Timestamp mismatch for seed {seed}")
    return main, baseline


def main() -> None:
    market = pd.read_csv(DATA, parse_dates=["timestamp"]).sort_values("timestamp")
    train = market[market["timestamp"] < TRAIN_END]
    test = market[market["timestamp"] >= TEST_START].reset_index(drop=True)
    price = test["rrp_AUD_per_MWh"].to_numpy(float)
    q33, q67 = np.quantile(train["rrp_AUD_per_MWh"].to_numpy(float), [1 / 3, 2 / 3])
    q99_abs = float(np.quantile(np.abs(train["rrp_AUD_per_MWh"].to_numpy(float)), 0.99))

    sensitivity_rows = []
    segment_rows = []
    segments = {
        "positive_RRP": price > 0,
        "negative_RRP": price < 0,
        "zero_RRP": price == 0,
        "high_abs_RRP_train_q99": np.abs(price) >= q99_abs,
    }
    schemes = {
        "abs_floor_1": "max(abs(RRP), 1.0) [primary]",
        "abs_floor_5": "max(abs(RRP), 5.0)",
        "positive_floor_0": "max(RRP, 0.0)",
    }

    for seed in SEEDS:
        main_pred, baseline = load_seed(seed)
        actual = np.maximum(main_pred["actual_wind_generation_MWh"].to_numpy(float), 0.0)
        proposed = main_pred["q50"].to_numpy(float)
        reference = baseline["CostSensitive"].to_numpy(float)
        for scheme, definition in schemes.items():
            proposed_loss = exposure_loss(actual, proposed, price, scheme).sum()
            reference_loss = exposure_loss(actual, reference, price, scheme).sum()
            sensitivity_rows.append({
                "seed": seed,
                "price_scheme": scheme,
                "definition": definition,
                "main_TEL_AUD_equivalent": float(proposed_loss),
                "cost_sensitive_TEL_AUD_equivalent": float(reference_loss),
                "EVC_pct_vs_cost_sensitive": float(100.0 * (1.0 - proposed_loss / reference_loss)),
            })
        primary_main_loss = exposure_loss(actual, proposed, price, "abs_floor_1")
        primary_reference_loss = exposure_loss(actual, reference, price, "abs_floor_1")
        for segment, mask in segments.items():
            main_loss = float(primary_main_loss[mask].sum())
            reference_loss = float(primary_reference_loss[mask].sum())
            segment_rows.append({
                "seed": seed,
                "segment": segment,
                "n_intervals": int(mask.sum()),
                "share_pct": float(mask.mean() * 100.0),
                "mean_RRP_AUD_per_MWh": float(price[mask].mean()) if mask.any() else np.nan,
                "mean_abs_RRP_AUD_per_MWh": float(np.abs(price[mask]).mean()) if mask.any() else np.nan,
                "main_TEL_AUD_equivalent": main_loss,
                "cost_sensitive_TEL_AUD_equivalent": reference_loss,
                "EVC_pct_vs_cost_sensitive": float(100.0 * (1.0 - main_loss / reference_loss)) if reference_loss else np.nan,
            })

    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(TABLES / "market_price_sensitivity.csv", index=False)
    segments_df = pd.DataFrame(segment_rows)
    segments_df.to_csv(TABLES / "market_price_audit_by_seed.csv", index=False)
    summary = segments_df.groupby("segment", as_index=False).agg(
        n_intervals=("n_intervals", "first"),
        share_pct=("share_pct", "first"),
        mean_RRP_AUD_per_MWh=("mean_RRP_AUD_per_MWh", "first"),
        mean_abs_RRP_AUD_per_MWh=("mean_abs_RRP_AUD_per_MWh", "first"),
        main_TEL_mean_AUD_equivalent=("main_TEL_AUD_equivalent", "mean"),
        main_TEL_sd_AUD_equivalent=("main_TEL_AUD_equivalent", "std"),
        cost_sensitive_TEL_mean_AUD_equivalent=("cost_sensitive_TEL_AUD_equivalent", "mean"),
        cost_sensitive_TEL_sd_AUD_equivalent=("cost_sensitive_TEL_AUD_equivalent", "std"),
        EVC_mean_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "mean"),
        EVC_sd_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "std"),
    )
    summary.to_csv(TABLES / "market_price_audit_summary.csv", index=False)

    manifest = {
        "status": "passed_frozen_ex_post_market_price_audit",
        "seeds": list(SEEDS),
        "primary_price_scheme": "max(abs(RRP), 1.0)",
        "alternative_price_schemes": ["max(abs(RRP), 5.0)", "max(RRP, 0.0)"],
        "price_source": "same-interval VIC regional reference price in the processed AEMO--NEM file",
        "test_price_used_for_prediction": False,
        "train_price_q33_AUD_per_MWh": float(q33),
        "train_price_q67_AUD_per_MWh": float(q67),
        "train_abs_price_q99_AUD_per_MWh": q99_abs,
        "outputs": [
            "results/tables/market_price_sensitivity.csv",
            "results/tables/market_price_audit_by_seed.csv",
            "results/tables/market_price_audit_summary.csv",
        ],
    }
    (REPRO / "market_price_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(sensitivity.groupby(["price_scheme", "definition"]).agg(
        main_TEL_mean_AUD_equivalent=("main_TEL_AUD_equivalent", "mean"),
        main_TEL_sd_AUD_equivalent=("main_TEL_AUD_equivalent", "std"),
        cost_sensitive_TEL_mean_AUD_equivalent=("cost_sensitive_TEL_AUD_equivalent", "mean"),
        cost_sensitive_TEL_sd_AUD_equivalent=("cost_sensitive_TEL_AUD_equivalent", "std"),
        EVC_mean_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "mean"),
        EVC_sd_pct_vs_cost_sensitive=("EVC_pct_vs_cost_sensitive", "std"),
    ).reset_index().to_string(index=False))
    print("\nPrice thresholds:", {"q33": q33, "q67": q67, "abs_q99": q99_abs})


if __name__ == "__main__":
    main()
