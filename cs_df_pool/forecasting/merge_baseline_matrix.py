#!/usr/bin/env python3
"""Merge all completed TCN seeds into the expanded Gate 2 baseline matrix."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"


def main() -> None:
    matrix_path = TABLE_DIR / "model_comparison_metrics.csv"
    current = pd.read_csv(matrix_path)
    current = current[current["model"] != "TCN_CQR"]
    tcn = pd.read_csv(TABLE_DIR / "forecasting_metrics.csv")
    tcn = tcn[tcn["method"] == "TCN"].copy().rename(columns={"method": "model"})
    tcn["model"] = "TCN_CQR"
    tcn["cqr_margin_MWh"] = float("nan")
    metric_columns = [
        "mae_MWh", "rmse_MWh", "nMAE", "nRMSE", "pinball_loss_MWh",
        "PICP", "PINAW", "nominal_coverage", "n_samples",
    ]
    columns = ["model", "split", "seed", "cqr_margin_MWh", *metric_columns]
    merged = pd.concat([tcn[columns], current], ignore_index=True)
    merged.to_csv(matrix_path, index=False)
    merged[merged["split"].isin(["validation_calibration", "test"])].to_csv(
        TABLE_DIR / "model_comparison_summary.csv", index=False
    )
    print(f"Merged {len(tcn)} TCN rows into {matrix_path}")


if __name__ == "__main__":
    main()
