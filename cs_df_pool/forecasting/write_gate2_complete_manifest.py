#!/usr/bin/env python3
"""Write a compact manifest for the complete Gate 2 baseline matrix."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
REPRO_DIR = ROOT / "results" / "reproducibility"


def main() -> None:
    metrics = pd.read_csv(TABLE_DIR / "model_comparison_metrics.csv")
    test = metrics[metrics["split"] == "test"]
    models = ["TCN_Raw", "TCN_CQR", "PatchTST_lite", "DLinear", "LightGBMQuantile", "HGBQuantile", "RandomForest", "KNN", "BiGRU", "LSTM"]
    payload = {
        "protocol": "Gate 2 complete baseline matrix with validation-only CQR",
        "data_split": {
            "train_end": "2020-04-18 16:30:00",
            "validation_end": "2020-11-23 20:00:00",
            "validation_calibration_fraction": 0.30,
            "context_steps": 336,
            "horizon_steps": 1,
        },
        "model_families": {
            "uncalibrated_control": ["TCN_Raw"],
            "primary_deep_baseline": ["TCN_CQR"],
            "machine_learning": ["HGBQuantile", "RandomForest", "LightGBMQuantile", "KNN"],
            "classical_deep_learning": ["BiGRU", "LSTM"],
            "modern_time_series": ["PatchTST_lite", "DLinear"],
        },
        "models": models,
        "development_seeds": {model: sorted(test.loc[test["model"] == model, "seed"].unique().tolist())
                               for model in models},
        "test_tuning": False,
        "test_interval_calibration": False,
        "causal_adaptive_variant": {
            "model": "AdaptiveCQR_TCN",
            "window_candidates": [48, 96, 336, 672],
            "window_selection_split": "validation_calibration_only",
            "selected_window_by_seed": {"17": 96, "23": 96, "31": 96},
            "test_update": "prior_realized_observation_only",
        },
        "artifacts": [
            "results/tables/model_comparison_metrics.csv",
            "results/tables/model_comparison_test_summary.csv",
            "results/tables/adaptive_tcn_metrics.csv",
            "results/reproducibility/adaptive_cqr_selection.json",
        ],
    }
    path = REPRO_DIR / "gate2_complete_baseline_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
