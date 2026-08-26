#!/usr/bin/env python3
"""Improve the strongest CQR-TCN baseline with causal rolling calibration.

The TCN weights and raw quantile forecasts remain frozen. A rolling CQR
calibrator updates the interval margin only after each realised one-step
observation, so the next prediction uses historical information only.
Window selection is performed on the held-out validation-calibration segment;
the test period is never used to choose the window.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from cs_df_pool.forecasting import train_gate2 as base


ROOT = base.ROOT
RESULTS = ROOT / "results"
PREDICTION_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"
REPRO_DIR = RESULTS / "reproducibility"


def nonconformity(actual: np.ndarray, raw_pred: np.ndarray) -> np.ndarray:
    return np.maximum.reduce([
        raw_pred[:, 0] - actual,
        actual - raw_pred[:, 2],
        np.zeros(len(actual), dtype=np.float64),
    ])


def rolling_cqr(raw_pred: np.ndarray, actual: np.ndarray, initial_scores: np.ndarray,
                window: int, nominal: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Return causal adaptive intervals and the margin used at each step."""
    scores = list(np.asarray(initial_scores[-window:], dtype=np.float64))
    calibrated = np.empty_like(raw_pred, dtype=np.float64)
    margins = np.empty(len(raw_pred), dtype=np.float64)
    for i in range(len(raw_pred)):
        ordered = np.sort(np.asarray(scores, dtype=np.float64))
        rank = min(max(int(np.ceil((len(ordered) + 1) * nominal)), 1), len(ordered))
        margin = float(ordered[rank - 1])
        margins[i] = margin
        calibrated[i, 0] = raw_pred[i, 0] - margin
        calibrated[i, 1] = raw_pred[i, 1]
        calibrated[i, 2] = max(raw_pred[i, 2] + margin, calibrated[i, 1])
        scores.append(float(nonconformity(actual[i:i + 1], raw_pred[i:i + 1])[0]))
        if len(scores) > window:
            scores.pop(0)
    return calibrated, margins


def choose_window(raw_cal: np.ndarray, actual_cal: np.ndarray,
                  initial_scores: np.ndarray, windows: List[int],
                  train_mean: float, train_range: float) -> Tuple[int, Dict[str, Dict[str, float]]]:
    results: Dict[str, Dict[str, float]] = {}
    for window in windows:
        pred, _ = rolling_cqr(raw_cal, actual_cal, initial_scores, window)
        values = base.metric_values(actual_cal, pred, train_mean, train_range)
        results[str(window)] = {"PICP": values["PICP"], "PINAW": values["PINAW"],
                                "pinball_loss_MWh": values["pinball_loss_MWh"]}
    # Primary selection criterion is absolute coverage error; width is a tie-break.
    selected = min(windows, key=lambda w: (
        abs(results[str(w)]["PICP"] - 0.8), results[str(w)]["PINAW"]
    ))
    return selected, results


def main() -> None:
    forecast = pd.read_csv(PREDICTION_DIR / "baseline_forecasts.csv", parse_dates=["timestamp"])
    forecast = forecast.sort_values(["split", "timestamp"]).reset_index(drop=True)
    calibration = json.loads((REPRO_DIR / "gate2_cqr_calibration.json").read_text())
    val_cal_start = pd.Timestamp(calibration["calibration_start"])
    val_cal_end = pd.Timestamp(calibration["calibration_end"])
    nominal = float(calibration["nominal_coverage"])
    val = forecast[forecast["split"] == "validation"].copy()
    test = forecast[forecast["split"] == "test"].copy()
    cal_mask = (val["timestamp"] >= val_cal_start) & (val["timestamp"] <= val_cal_end)
    tune = val[~cal_mask].copy()
    cal = val[cal_mask].copy()
    if len(cal) == 0 or len(tune) == 0:
        raise ValueError("Validation tune/calibration partitions are empty")
    stats = base.standard_stats(
        pd.read_csv(ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"),
        pd.read_csv(ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv", parse_dates=["timestamp"])["timestamp"].to_numpy() < pd.Timestamp("2020-04-18 16:30:00"),
    )
    train_mean = stats["target"]["mean"]
    train_range = stats["target"]["train_range"]
    windows = [48, 96, 336, 672]
    metric_rows: List[Dict[str, object]] = []
    selection: Dict[str, object] = {"method": "rolling adaptive CQR", "nominal_coverage": nominal,
                                    "candidate_windows": windows, "test_used_for_selection": False,
                                    "seeds": {}}
    for seed in [17, 23, 31]:
        name = f"tcn_seed{seed}"
        raw_tune = np.column_stack([tune[f"{name}_raw_q10"], tune[f"{name}_raw_q50"], tune[f"{name}_raw_q90"]])
        raw_cal = np.column_stack([cal[f"{name}_raw_q10"], cal[f"{name}_raw_q50"], cal[f"{name}_raw_q90"]])
        raw_test = np.column_stack([test[f"{name}_raw_q10"], test[f"{name}_raw_q50"], test[f"{name}_raw_q90"]])
        y_tune = tune["actual_wind_generation_MWh"].to_numpy(dtype=np.float64)
        y_cal = cal["actual_wind_generation_MWh"].to_numpy(dtype=np.float64)
        y_test = test["actual_wind_generation_MWh"].to_numpy(dtype=np.float64)
        tune_scores = nonconformity(y_tune, raw_tune)
        selected_window, validation_results = choose_window(
            raw_cal, y_cal, tune_scores, windows, train_mean, train_range
        )
        calibration_scores = nonconformity(y_cal, raw_cal)
        adaptive_test, margins = rolling_cqr(raw_test, y_test, calibration_scores, selected_window, nominal)
        static_test = np.column_stack([test[f"{name}_q10"], test[f"{name}_q50"], test[f"{name}_q90"]])
        static_values = base.metric_values(y_test, static_test, train_mean, train_range)
        adaptive_values = base.metric_values(y_test, adaptive_test, train_mean, train_range)
        metric_rows.append({"model": "TCN_CQR", "variant": "static", "split": "test", "seed": seed, **static_values})
        metric_rows.append({"model": "AdaptiveCQR_TCN", "variant": "rolling", "split": "test", "seed": seed, **adaptive_values})
        pd.DataFrame({"timestamp": test["timestamp"].to_numpy(), "split": "test",
                      "actual_wind_generation_MWh": y_test,
                      "q10": adaptive_test[:, 0], "q50": adaptive_test[:, 1], "q90": adaptive_test[:, 2],
                      "margin_MWh": margins}).to_csv(
                          PREDICTION_DIR / f"adaptive_tcn_seed{seed}_test.csv", index=False)
        selection["seeds"][str(seed)] = {"selected_window": selected_window,
                                          "validation_calibration": validation_results,
                                          "initial_calibration_scores": int(len(calibration_scores))}
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(TABLE_DIR / "adaptive_tcn_metrics.csv", index=False)
    with (REPRO_DIR / "adaptive_cqr_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    print(f"Wrote {TABLE_DIR / 'adaptive_tcn_metrics.csv'}")


if __name__ == "__main__":
    main()
