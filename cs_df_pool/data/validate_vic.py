"""Gate 1 validation for the frozen VIC NEM dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
import yaml

from cs_df_pool.data.load_vic import CONTINUOUS_COLUMNS, load_vic, split_by_time


EXPECTED_ROWS = 70_128
EXPECTED_REGION = "VIC"
EXPECTED_START = "2017-07-01 00:00:00"
EXPECTED_END = "2021-06-30 23:30:00"
EXPECTED_FREQUENCY = pd.Timedelta(minutes=30)


def _json_value(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _numeric_summary(series: pd.Series) -> Dict[str, Optional[Union[float, int]]]:
    quantiles = series.quantile([0.01, 0.33, 0.50, 0.67, 0.99])
    return {
        "count": int(series.notna().sum()),
        "mean": float(series.mean()),
        "std": float(series.std(ddof=0)),
        "min": float(series.min()),
        "max": float(series.max()),
        "q01": float(quantiles.loc[0.01]),
        "q33": float(quantiles.loc[0.33]),
        "q50": float(quantiles.loc[0.50]),
        "q67": float(quantiles.loc[0.67]),
        "q99": float(quantiles.loc[0.99]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(dataset_path: Path, config_path: Path, report_dir: Path) -> bool:
    with config_path.open() as handle:
        config = yaml.safe_load(handle)

    df = load_vic(dataset_path)
    split_config = config["protocol"]["split"]
    partitions = split_by_time(
        df,
        split_config["train_end_exclusive"],
        split_config["validation_end_exclusive"],
    )

    timestamp = df["timestamp"]
    time_diffs = timestamp.diff().dropna()
    diff_counts = {str(key): int(value) for key, value in time_diffs.value_counts().items()}
    duplicate_timestamps = int(timestamp.duplicated().sum())
    missing_values = {column: int(df[column].isna().sum()) for column in CONTINUOUS_COLUMNS}
    negative_wind_rows = int((df["wind_generation_MWh"] < 0).sum())
    negative_price_rows = int((df["rrp_AUD_per_MWh"] < 0).sum())
    zero_price_rows = int((df["rrp_AUD_per_MWh"] == 0).sum())

    train = partitions["train"]
    train_only_statistics = {
        column: _numeric_summary(train[column]) for column in CONTINUOUS_COLUMNS
    }

    checks = {
        "required_columns_present": set(CONTINUOUS_COLUMNS).issubset(df.columns),
        "expected_row_count": len(df) == EXPECTED_ROWS,
        "single_region_vic": sorted(df["region"].dropna().unique().tolist()) == [EXPECTED_REGION],
        "expected_start": str(timestamp.iloc[0]) == EXPECTED_START,
        "expected_end": str(timestamp.iloc[-1]) == EXPECTED_END,
        "timestamps_monotonic": bool(timestamp.is_monotonic_increasing),
        "timestamps_unique": duplicate_timestamps == 0,
        "all_intervals_30_minutes": bool((time_diffs == EXPECTED_FREQUENCY).all()),
        "no_missing_continuous_values": sum(missing_values.values()) == 0,
        "nonempty_train_validation_test": all(len(partition) > 0 for partition in partitions.values()),
        "split_covers_all_rows": sum(len(partition) for partition in partitions.values()) == len(df),
    }

    split_rows = []
    for name, partition in partitions.items():
        split_rows.append(
            {
                "partition": name,
                "rows": len(partition),
                "start": str(partition["timestamp"].iloc[0]),
                "end_inclusive": str(partition["timestamp"].iloc[-1]),
                "fit_statistics": name == "train",
            }
        )

    feature_audit = pd.DataFrame(
        [
            {
                "feature": "wind_generation_MWh",
                "role": "lagged predictor",
                "latest_allowed_observation": "t",
                "target_time": "t+1",
                "future_observation_allowed": False,
            },
            {
                "feature": "rrp_AUD_per_MWh",
                "role": "lagged market-state predictor",
                "latest_allowed_observation": "t",
                "target_time": "t+1",
                "future_observation_allowed": False,
            },
            {
                "feature": "total_demand_MWh",
                "role": "lagged auxiliary predictor",
                "latest_allowed_observation": "t",
                "target_time": "t+1",
                "future_observation_allowed": False,
            },
            {
                "feature": "solar_generation_MWh",
                "role": "lagged auxiliary predictor",
                "latest_allowed_observation": "t",
                "target_time": "t+1",
                "future_observation_allowed": False,
            },
            {
                "feature": "rooftop_pv_MWh",
                "role": "lagged auxiliary predictor",
                "latest_allowed_observation": "t",
                "target_time": "t+1",
                "future_observation_allowed": False,
            },
            {
                "feature": "rrp_AUD_per_MWh(t+1)",
                "role": "ex-post economic evaluation only",
                "latest_allowed_observation": "not available at decision time",
                "target_time": "t+1",
                "future_observation_allowed": True,
            },
        ]
    )

    warnings = {
        "negative_wind_rows": negative_wind_rows,
        "negative_price_rows": negative_price_rows,
        "zero_price_rows": zero_price_rows,
        "price_max_AUD_per_MWh": float(df["rrp_AUD_per_MWh"].max()),
        "wind_min_MWh": float(df["wind_generation_MWh"].min()),
        "note": "Negative values and extreme prices are reported for Gate 3 economic-policy decisions; they are not silently removed at Gate 1.",
    }

    report: Dict[str, Any] = {
        "gate": "Gate 1 - Data and information-availability lock",
        "passed": all(checks.values()),
        "dataset": {
            "path": str(dataset_path),
            "sha256": _sha256(dataset_path),
            "rows": len(df),
            "columns": list(df.columns),
            "start": str(timestamp.iloc[0]),
            "end": str(timestamp.iloc[-1]),
            "region_values": sorted(df["region"].dropna().unique().tolist()),
        },
        "checks": checks,
        "missing_values": missing_values,
        "timestamp_difference_counts": diff_counts,
        "warnings": warnings,
        "train_only_statistics": train_only_statistics,
        "split_rows": split_rows,
        "feature_availability": feature_audit.to_dict(orient="records"),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=_json_value) + "\n"
    )
    pd.DataFrame(split_rows).to_csv(report_dir / "split_summary.csv", index=False)
    feature_audit.to_csv(report_dir / "feature_availability_audit.csv", index=False)
    (report_dir / "train_only_statistics.json").write_text(
        json.dumps(train_only_statistics, indent=2, sort_keys=True) + "\n"
    )
    return bool(report["passed"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("FVAI/data/processed/VIC_NEM_30min_2017-2021.csv"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/provenance/experiment_vic.yaml"),
    )
    parser.add_argument("--report-dir", type=Path, default=Path("FVAI/results"))
    args = parser.parse_args()
    return 0 if validate(args.dataset, args.config, args.report_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
