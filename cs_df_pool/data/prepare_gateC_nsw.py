#!/usr/bin/env python3
"""Prepare the NSW companion table for Gate C from the frozen NEM archive.

The source Stata file repeats regional fields on generator-level rows.  This
script keeps NSW rows, verifies that the regional fields are constant within
each timestamp, collapses them to one row per 30-minute interval, and writes
the same schema used by the locked VIC experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SOURCE_COLUMNS = [
    "DateTime", "STATE", "WindGen", "RRP", "Total_DemandMWh", "SolarGen", "RoofPV_MWh",
]
REGIONAL_COLUMNS = ["WindGen", "RRP", "Total_DemandMWh", "SolarGen", "RoofPV_MWh"]
OUTPUT_COLUMNS = [
    "timestamp", "region", "STATE", "wind_generation_MWh", "rrp_AUD_per_MWh",
    "total_demand_MWh", "solar_generation_MWh", "rooftop_pv_MWh",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source: Path, output: Path, report_path: Path) -> dict[str, object]:
    chunks = []
    reader = pd.read_stata(source, columns=SOURCE_COLUMNS, chunksize=200_000)
    for chunk in reader:
        chunk = chunk[chunk["STATE"].astype(str).eq("NSW")].copy()
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError("The source archive contains no NSW rows")

    raw = pd.concat(chunks, ignore_index=True)
    raw["DateTime"] = pd.to_datetime(raw["DateTime"])
    raw = raw.sort_values("DateTime", kind="mergesort").reset_index(drop=True)

    consistency_rows = []
    grouped = raw.groupby("DateTime", sort=True, observed=True)
    for column in REGIONAL_COLUMNS:
        maxima = grouped[column].max()
        minima = grouped[column].min()
        difference = (maxima - minima).abs()
        tolerance = 1e-5 if column != "WindGen" else 1e-4
        inconsistent = int((difference > tolerance).sum())
        consistency_rows.append({
            "field": column,
            "max_within_timestamp_range": float(difference.max()),
            "tolerance": tolerance,
            "inconsistent_timestamps": inconsistent,
        })
        if inconsistent:
            raise AssertionError(f"Regional field {column} is not constant within timestamp")

    collapsed = grouped[REGIONAL_COLUMNS].first().reset_index()
    collapsed["region"] = "NSW"
    collapsed["STATE"] = "NSW"
    collapsed = collapsed.rename(columns={
        "DateTime": "timestamp",
        "WindGen": "wind_generation_MWh",
        "RRP": "rrp_AUD_per_MWh",
        "Total_DemandMWh": "total_demand_MWh",
        "SolarGen": "solar_generation_MWh",
        "RoofPV_MWh": "rooftop_pv_MWh",
    })
    collapsed = collapsed[OUTPUT_COLUMNS].sort_values("timestamp").reset_index(drop=True)

    timestamp = collapsed["timestamp"]
    diffs = timestamp.diff().dropna()
    checks = {
        "region_only_nsw": bool(collapsed["region"].eq("NSW").all()),
        "rows_match_expected_half_hours": len(collapsed) == 70_128,
        "start_matches_vic_protocol": str(timestamp.iloc[0]) == "2017-07-01 00:00:00",
        "end_matches_vic_protocol": str(timestamp.iloc[-1]) == "2021-06-30 23:30:00",
        "timestamps_unique": bool(not timestamp.duplicated().any()),
        "timestamps_monotonic": bool(timestamp.is_monotonic_increasing),
        "all_intervals_30_minutes": bool((diffs == pd.Timedelta(minutes=30)).all()),
        "no_missing_values": int(collapsed.isna().sum().sum()) == 0,
    }
    if not all(checks.values()):
        raise AssertionError(f"NSW Gate C data checks failed: {checks}")

    output.parent.mkdir(parents=True, exist_ok=True)
    collapsed.to_csv(output, index=False, float_format="%.10g")
    report = {
        "gate": "Gate C - NSW external-validity data lock",
        "source": str(source),
        "source_sha256": sha256(source),
        "output": str(output),
        "output_sha256": sha256(output),
        "source_rows_retained": int(len(raw)),
        "collapsed_rows": int(len(collapsed)),
        "checks": checks,
        "regional_field_consistency": consistency_rows,
        "states_present_in_source": ["NSW", "QLD", "VIC"],
        "states_with_records_in_source": ["NSW", "QLD", "VIC"],
        "note": "SA and TAS are categorical levels in the Stata schema but have no records in this archive; NSW is the predeclared second region.",
        "protocol": {
            "frequency": "30min",
            "coverage": "2017-07-01 through 2021-06-30",
            "columns": OUTPUT_COLUMNS,
            "future_price_used_for_fit": False,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/NSW_NEM_30min_2017-2021.csv"))
    parser.add_argument("--report", type=Path, default=Path("results/reproducibility/gateC_nsw_data_manifest.json"))
    args = parser.parse_args()
    report = prepare(args.source, args.output, args.report)
    print(json.dumps(report["checks"], indent=2))


if __name__ == "__main__":
    main()
