#!/usr/bin/env python3
"""Add the uncalibrated TCN quantile output as an explicit Gate 2 control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cs_df_pool.forecasting import train_gate2 as base


ROOT = Path(__file__).resolve().parents[2]
PREDICTION_DIR = ROOT / "results" / "predictions"
TABLE_PATH = ROOT / "results" / "tables" / "model_comparison_metrics.csv"
CALIBRATION_START = pd.Timestamp("2020-09-19 02:00:00")


def main() -> None:
    data = base.load_data(base.DATA_PATH)
    train_end = pd.Timestamp("2020-04-18 16:30:00")
    stats = base.standard_stats(data, data["timestamp"] < train_end)
    train_mean = stats["target"]["mean"]
    train_range = stats["target"]["train_range"]
    matrix = pd.read_csv(TABLE_PATH)
    rows = []
    # The prediction files retain both the calibrated q columns and the raw
    # network output, so no retraining is required for this control row.
    for seed in [17, 23, 31]:
        validation = pd.read_csv(PREDICTION_DIR / f"tcn_seed{seed}_validation.csv")
        test = pd.read_csv(PREDICTION_DIR / f"tcn_seed{seed}_test.csv")
        validation["timestamp"] = pd.to_datetime(validation["timestamp"])
        test["timestamp"] = pd.to_datetime(test["timestamp"])
        for split, frame in [
            ("validation", validation),
            ("validation_calibration", validation[validation["timestamp"] >= CALIBRATION_START]),
            ("test", test),
        ]:
            actual = frame["actual_wind_generation_MWh"].to_numpy(dtype=np.float64)
            pred = frame[["q10_raw", "q50_raw", "q90_raw"]].to_numpy(dtype=np.float64)
            values = base.metric_values(actual, pred, train_mean, train_range)
            rows.append({"model": "TCN_Raw", "split": split, "seed": seed,
                         "cqr_margin_MWh": 0.0, **values})
    restored = pd.DataFrame(rows)
    matrix = matrix[matrix["model"] != "TCN_Raw"]
    pd.concat([matrix, restored], ignore_index=True).to_csv(TABLE_PATH, index=False)
    print(f"Added {len(restored)} uncalibrated TCN rows to {TABLE_PATH}")


if __name__ == "__main__":
    main()
