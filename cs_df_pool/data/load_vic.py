"""Load and split the frozen VIC NEM dataset.

This module contains only deterministic data-access utilities. It deliberately
does not fit scalers or impute values so that validation code can verify that
those operations are performed on the training partition only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "region",
    "wind_generation_MWh",
    "rrp_AUD_per_MWh",
    "total_demand_MWh",
    "solar_generation_MWh",
    "rooftop_pv_MWh",
]

CONTINUOUS_COLUMNS = [
    "wind_generation_MWh",
    "rrp_AUD_per_MWh",
    "total_demand_MWh",
    "solar_generation_MWh",
    "rooftop_pv_MWh",
]


def load_vic(path: Union[str, Path]) -> pd.DataFrame:
    """Read the processed VIC CSV with a normalized timestamp column."""

    path = Path(path)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    train_end_exclusive: str,
    validation_end_exclusive: str,
) -> Dict[str, pd.DataFrame]:
    """Create non-overlapping chronological train/validation/test partitions."""

    train_end = pd.Timestamp(train_end_exclusive)
    validation_end = pd.Timestamp(validation_end_exclusive)
    if train_end >= validation_end:
        raise ValueError("Train end must precede validation end")

    timestamp = df["timestamp"]
    masks = {
        "train": timestamp < train_end,
        "validation": (timestamp >= train_end) & (timestamp < validation_end),
        "test": timestamp >= validation_end,
    }
    partitions = {name: df.loc[mask].copy() for name, mask in masks.items()}
    if sum(len(partition) for partition in partitions.values()) != len(df):
        raise AssertionError("Time split does not cover every row exactly once")
    if any(len(partition) == 0 for partition in partitions.values()):
        raise AssertionError("At least one time split is empty")
    return partitions
