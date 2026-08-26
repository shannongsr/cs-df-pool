#!/usr/bin/env python3
"""Restore seed-17 screening rows from the saved prediction files.

The seed-17 models were already trained and their validation/test predictions
were saved before the multi-seed reruns. This utility reconstructs their
metrics without retraining and keeps the complete matrix reproducible.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

from cs_df_pool.forecasting import train_gate2 as base


ROOT = base.ROOT
TABLE_PATH = ROOT / "results" / "tables" / "model_comparison_metrics.csv"
PREDICTION_DIR = ROOT / "results" / "predictions"


def main() -> None:
    data = base.load_data(base.DATA_PATH)
    timestamps = data["timestamp"].to_numpy()
    train_end = pd.Timestamp("2020-04-18 16:30:00")
    val_end = pd.Timestamp("2020-11-23 20:00:00")
    cal_start = pd.Timestamp("2020-09-19 02:00:00")
    stats = base.standard_stats(data, timestamps < train_end)
    target_mean = stats["target"]["mean"]
    target_range = stats["target"]["train_range"]
    records = []
    for model in ["BiGRU", "LSTM", "HGBQuantile", "RandomForest"]:
        frame = pd.read_csv(PREDICTION_DIR / f"{model}_seed17_validation.csv")
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        test = pd.read_csv(PREDICTION_DIR / f"{model}_seed17_test.csv")
        test["timestamp"] = pd.to_datetime(test["timestamp"])
        for split, current in [("validation", frame),
                               ("validation_calibration", frame[frame["timestamp"] >= cal_start]),
                               ("test", test)]:
            actual = current["actual_wind_generation_MWh"].to_numpy(dtype=np.float64)
            pred = current[["q10", "q50", "q90"]].to_numpy(dtype=np.float64)
            raw = current[["q10_raw", "q50_raw", "q90_raw"]].to_numpy(dtype=np.float64)
            values = base.metric_values(actual, pred, target_mean, target_range)
            margin = float(np.median(pred[:, 2] - raw[:, 2]))
            records.append({"model": model, "split": split, "seed": 17,
                            "cqr_margin_MWh": margin, **values})
    restored = pd.DataFrame(records)
    existing = pd.read_csv(TABLE_PATH)
    existing = existing[~((existing["seed"] == 17) & existing["model"].isin(restored["model"]))]
    pd.concat([existing, restored], ignore_index=True).to_csv(TABLE_PATH, index=False)
    print(f"Restored {len(restored)} seed-17 rows into {TABLE_PATH}")


if __name__ == "__main__":
    main()
