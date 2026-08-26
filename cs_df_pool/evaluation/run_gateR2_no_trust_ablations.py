#!/usr/bin/env python3
"""R2 no-trust ablations for pooling objectives and decision-shift sources.

All variants reuse the frozen Gate-2 component forecasts, chronological
partitions, rolling CQR protocol, and three development seeds. No variant
uses a trust-region term or test outcomes/prices for parameter estimation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cs_df_pool.decision.df_pool import economic_loss, metrics, nonconformity, pool_quantiles, rolling_cqr
from cs_df_pool.evaluation.workflow_utils import (
    FIXED_WINDOW, LOSS_DIR, NOMINAL, PREDICTION_DIR, REPRO_DIR, SEEDS,
    TABLE_DIR, fit_weights, load_components, load_market, paired_stats,
    shifted_interval,
)

TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
UNDER, OVER, TAU = 2, 1, 2 / 3
RATIO = "2:1"

VARIANTS: Tuple[Tuple[str, str, str], ...] = (
    ("EqualWeight_AnchorShift", "equal", "anchor"),
    ("PinballOnly_AnchorShift", "pinball", "anchor"),
    ("EconomicOnly_AnchorShift", "economic", "anchor"),
    ("Joint_AnchorShift", "joint", "anchor"),
    ("Joint_PriceWeightedAnchorShift", "joint", "weighted_anchor"),
    ("Joint_PooledResidualShift", "joint", "pooled"),
    ("Joint_NoShift", "joint", "none"),
)


def weighted_quantile(values: np.ndarray, quantile: float,
                      weights: np.ndarray) -> float:
    """Return the left-continuous empirical weighted quantile."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape:
        raise ValueError("values and weights must be aligned one-dimensional arrays")
    if not 0.0 <= quantile <= 1.0 or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("invalid quantile or weights")
    order = np.argsort(values, kind="mergesort")
    cumulative = np.cumsum(weights[order])
    index = min(
        int(np.searchsorted(cumulative, quantile * cumulative[-1], side="left")),
        len(values) - 1,
    )
    return float(values[order][index])


def fit_variant_weights(kind: str, components: np.ndarray, actual: np.ndarray,
                        price: np.ndarray) -> Dict[str, object]:
    if kind == "equal":
        weights = np.full(components.shape[1], 1.0 / components.shape[1])
        return {"weights": weights, "objective": np.nan,
                "economic_coef": 0.0, "pinball_coef": 0.0,
                "trust_coef": 0.0, "trust_radius": None}
    coefficients = {
        "pinball": (0.0, 1.0),
        "economic": (1.0, 0.0),
        "joint": (1.0, 0.20),
    }
    economic_coef, pinball_coef = coefficients[kind]
    return fit_weights(
        components, actual, price, economic_coef=economic_coef,
        pinball_coef=pinball_coef, trust_coef=0.0, trust_radius=None,
    )


def build_seed(seed: int, market: pd.DataFrame) -> Dict[str, List[dict]]:
    validation = market[(market["timestamp"] >= TRAIN_END) &
                        (market["timestamp"] < VAL_END)].reset_index(drop=True)
    test = market[market["timestamp"] >= VAL_END].reset_index(drop=True)
    y_val = np.maximum(validation["wind_generation_MWh"].to_numpy(float), 0.0)
    p_val = validation["rrp_AUD_per_MWh"].to_numpy(float)
    y_test = np.maximum(test["wind_generation_MWh"].to_numpy(float), 0.0)
    p_test = test["rrp_AUD_per_MWh"].to_numpy(float)
    _, comp_val = load_components(seed, "validation")
    _, comp_test = load_components(seed, "test")
    tcn_val = pd.read_csv(
        PREDICTION_DIR / f"tcn_seed{seed}_validation.csv",
        parse_dates=["timestamp"],
    ).sort_values("timestamp").reset_index(drop=True)
    tune_n = int(round(0.70 * len(y_val)))

    fits = {
        kind: fit_variant_weights(kind, comp_val[:tune_n], y_val[:tune_n], p_val[:tune_n])
        for kind in ("equal", "pinball", "economic", "joint")
    }
    calibrated: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for kind, fit in fits.items():
        weights = np.asarray(fit["weights"], dtype=float)
        pooled_val = pool_quantiles(comp_val, weights)
        pooled_test = pool_quantiles(comp_test, weights)
        initial = nonconformity(y_val[:tune_n], pooled_val[:tune_n])
        val_cal, _ = rolling_cqr(
            pooled_val[tune_n:], y_val[tune_n:], initial, FIXED_WINDOW, NOMINAL,
        )
        calibration_scores = nonconformity(y_val[tune_n:], pooled_val[tune_n:])
        test_cal, _ = rolling_cqr(
            pooled_test, y_test, calibration_scores, FIXED_WINDOW, NOMINAL,
        )
        calibrated[kind] = (val_cal, test_cal)

    anchor_residual = y_val[:tune_n] - tcn_val["q50_raw"].to_numpy(float)[:tune_n]
    anchor_delta = float(np.quantile(anchor_residual, TAU))
    weighted_anchor_delta = weighted_quantile(
        anchor_residual, TAU, np.maximum(np.abs(p_val[:tune_n]), 1.0),
    )
    joint_weights = np.asarray(fits["joint"]["weights"], dtype=float)
    joint_pool_val = pool_quantiles(comp_val, joint_weights)
    pooled_delta = float(np.quantile(
        y_val[:tune_n] - joint_pool_val[:tune_n, 1], TAU,
    ))

    summary_rows: List[dict] = []
    daily_rows: List[dict] = []
    metric_rows: List[dict] = []
    weight_rows: List[dict] = []
    prediction_rows: List[pd.DataFrame] = []
    dates = test["timestamp"].dt.floor("D")
    for variant, objective_kind, shift_kind in VARIANTS:
        base = calibrated[objective_kind][1]
        delta = {
            "anchor": anchor_delta,
            "weighted_anchor": weighted_anchor_delta,
            "pooled": pooled_delta,
            "none": 0.0,
        }[shift_kind]
        decision_interval = shifted_interval(base, delta) if shift_kind != "none" else base.copy()
        losses = economic_loss(y_test, decision_interval[:, 1], p_test, UNDER, OVER)
        daily = pd.DataFrame({"date": dates, "loss": losses}).groupby("date")["loss"].sum()
        changed_endpoints = int(np.count_nonzero(
            (decision_interval[:, 0] != base[:, 0]) |
            (decision_interval[:, 2] != base[:, 2])
        ))
        summary_rows.append({
            "seed": seed, "variant": variant, "objective": objective_kind,
            "shift_source": shift_kind, "delta_MWh": delta,
            "surrogate_loss_AUD": float(losses.sum()),
            "mean_daily_loss_AUD": float(daily.mean()), "n_days": int(daily.size),
            "endpoint_adjustment_count": changed_endpoints,
        })
        metric_rows.append({"seed": seed, "variant": variant, **metrics(y_test, decision_interval)})
        for date, loss in daily.items():
            daily_rows.append({"seed": seed, "variant": variant, "date": date,
                               "daily_loss_AUD": float(loss)})
        for model_index, weight in enumerate(np.asarray(fits[objective_kind]["weights"], float)):
            weight_rows.append({"seed": seed, "variant": variant,
                                "objective": objective_kind,
                                "model_index": model_index, "weight": float(weight)})
        if variant in {
            "Joint_AnchorShift", "Joint_PriceWeightedAnchorShift",
            "Joint_PooledResidualShift", "Joint_NoShift",
        }:
            frame = test[["timestamp"]].copy()
            frame["seed"] = seed
            frame["variant"] = variant
            frame["actual_MWh"] = y_test
            frame["q10"] = decision_interval[:, 0]
            frame["decision_MWh"] = decision_interval[:, 1]
            frame["q90"] = decision_interval[:, 2]
            prediction_rows.append(frame)
    return {"summary": summary_rows, "daily": daily_rows, "metrics": metric_rows,
            "weights": weight_rows, "predictions": prediction_rows}


def main() -> None:
    market = load_market()
    results = [build_seed(seed, market) for seed in SEEDS]
    by_seed = pd.DataFrame([row for result in results for row in result["summary"]])
    daily = pd.DataFrame([row for result in results for row in result["daily"]])
    metric_frame = pd.DataFrame([row for result in results for row in result["metrics"]])
    weights = pd.DataFrame([row for result in results for row in result["weights"]])
    predictions = pd.concat(
        [frame for result in results for frame in result["predictions"]], ignore_index=True,
    )

    baseline = pd.read_csv(TABLE_DIR / "economic_baselines_by_seed.csv")
    baseline = baseline[(baseline["method"] == "CostSensitive") &
                        (baseline["penalty_ratio"] == RATIO)][["seed", "TEL_AUD_equivalent"]]
    baseline = baseline.rename(columns={"TEL_AUD_equivalent": "baseline_loss_AUD"})
    by_seed = by_seed.merge(baseline, on="seed", how="left", validate="many_to_one")
    by_seed["relative_reduction_pct"] = 100 * (
        1 - by_seed["surrogate_loss_AUD"] / by_seed["baseline_loss_AUD"]
    )
    summary = by_seed.groupby(["variant", "objective", "shift_source"], sort=False).agg(
        loss_mean_AUD=("surrogate_loss_AUD", "mean"),
        loss_sd_AUD=("surrogate_loss_AUD", "std"),
        relative_reduction_mean_pct=("relative_reduction_pct", "mean"),
        relative_reduction_sd_pct=("relative_reduction_pct", "std"),
        delta_mean_MWh=("delta_MWh", "mean"),
        endpoint_adjustment_count=("endpoint_adjustment_count", "sum"),
        n_seeds=("seed", "nunique"),
    ).reset_index()

    reference = daily[daily["variant"] == "Joint_AnchorShift"].groupby("date")["daily_loss_AUD"].mean()
    stats_rows = []
    for variant in [v[0] for v in VARIANTS if v[0] != "Joint_AnchorShift"]:
        comparator = daily[daily["variant"] == variant].groupby("date")["daily_loss_AUD"].mean()
        common = pd.concat([reference.rename("joint_anchor"), comparator.rename("comparator")], axis=1).dropna()
        row = paired_stats(
            common["joint_anchor"].to_numpy(), common["comparator"].to_numpy(),
            f"Joint_AnchorShift vs {variant}", RATIO,
        )
        row["n_calendar_days"] = row.pop("n_paired_days")
        row["n_seeds_averaged"] = len(SEEDS)
        row["inference_role"] = "R2_exploratory_ablation"
        stats_rows.append(row)
    statistics = pd.DataFrame(stats_rows)

    by_seed.to_csv(TABLE_DIR / "gateR2_no_trust_ablation_by_seed.csv", index=False)
    summary.to_csv(TABLE_DIR / "gateR2_no_trust_ablation_summary.csv", index=False)
    daily.to_csv(LOSS_DIR / "gateR2_no_trust_ablation_daily_losses.csv", index=False)
    statistics.to_csv(TABLE_DIR / "gateR2_no_trust_ablation_statistics.csv", index=False)
    metric_frame.to_csv(TABLE_DIR / "gateR2_no_trust_ablation_metrics.csv", index=False)
    weights.to_csv(TABLE_DIR / "gateR2_no_trust_ablation_weights.csv", index=False)
    predictions.to_csv(PREDICTION_DIR / "gateR2_no_trust_shift_predictions.csv", index=False)

    current = pd.read_csv(TABLE_DIR / "notrust_main_economic_by_seed.csv")
    current = current[current["penalty_ratio"] == RATIO].sort_values("seed")
    reproduced = by_seed[by_seed["variant"] == "Joint_AnchorShift"].sort_values("seed")
    max_difference = float(np.max(np.abs(
        current["TEL_AUD_equivalent"].to_numpy() - reproduced["surrogate_loss_AUD"].to_numpy()
    )))
    manifest = {
        "status": "complete", "gate": "R2", "trust_region_used": False,
        "seeds": SEEDS, "penalty_ratio": RATIO, "rolling_cqr_window": FIXED_WINDOW,
        "nominal_coverage": NOMINAL, "validation_tune_fraction": 0.70,
        "variants": [v[0] for v in VARIANTS],
        "price_weighted_anchor_shift": {
            "residual_source": "CQR--TCN raw median on validation-tune",
            "sample_weight": "max(abs(validation RRP), 1 AUD/MWh)",
            "quantile": TAU,
        },
        "joint_anchor_reproduction_max_abs_difference_AUD": max_difference,
        "test_prices_used_for_parameter_estimation": False,
        "statistical_unit": "220 calendar days after equal averaging across three seeds",
    }
    (REPRO_DIR / "gateR2_no_trust_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print("\nR2 exploratory paired comparisons")
    print(statistics[["comparison", "mean_improvement_AUD_equivalent",
                      "wilcoxon_p_value", "block_bootstrap_95ci_low",
                      "block_bootstrap_95ci_high"]].to_string(index=False))
    print(f"\nCurrent-mainline reproduction max difference: {max_difference:.6f} AUD")


if __name__ == "__main__":
    main()
