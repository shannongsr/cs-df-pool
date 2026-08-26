#!/usr/bin/env python3
"""Gate E2a: predeclared blocked temporal robustness on frozen VIC outputs.

This evaluator does not train, recalibrate, refit, or select a model. It uses
the frozen primary-ratio CS--DF-Pool and CostSensitive decisions, splits the
untouched test dates into four contiguous 55-day blocks, and evaluates full
and within-window 0.5% absolute-RRP-tail-trimmed exposure losses.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
LOSS_DIR = ROOT / "results" / "economic_losses"
REPRO_DIR = ROOT / "results" / "reproducibility"
PRED_DIR = ROOT / "results" / "predictions"

SEEDS = [17, 23, 31]
MAIN = "CS--DF-Pool"
REFERENCE = "CostSensitive"
WINDOW_COUNT = 4
DAYS_PER_WINDOW = 55
TAIL_FRACTION = 0.005
BLOCK_DAYS = 7
BOOTSTRAP_REPETITIONS = 5000
BOOTSTRAP_SEED = 20260824


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exposure_loss(actual: np.ndarray, forecast: np.ndarray, price: np.ndarray) -> np.ndarray:
    weight = np.maximum(np.abs(price), 1.0)
    under = np.maximum(actual - forecast, 0.0)
    over = np.maximum(forecast - actual, 0.0)
    return weight * (2.0 * under + over)


def circular_block_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    block_count = int(math.ceil(len(values) / BLOCK_DAYS))
    starts = rng.integers(0, len(values), size=(BOOTSTRAP_REPETITIONS, block_count))
    offsets = np.arange(BLOCK_DAYS, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % len(values)
    samples = indices.reshape(BOOTSTRAP_REPETITIONS, -1)[:, : len(values)]
    means = values[samples].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def load_frozen_frame() -> tuple[pd.DataFrame, list[Path]]:
    decision_path = PRED_DIR / "gate3_decisions_all_seeds.csv"
    decisions = pd.read_csv(decision_path, parse_dates=["timestamp"])
    used = [decision_path]
    frames: list[pd.DataFrame] = []
    for seed in SEEDS:
        main_path = PRED_DIR / f"notrust_cs_dfpool_seed{seed}_test.csv"
        main = pd.read_csv(main_path, parse_dates=["timestamp"])
        main = main[["timestamp", "actual_wind_generation_MWh", "forecast_2_1"]].copy()
        reference = decisions.loc[
            decisions["seed"].eq(seed),
            ["timestamp", "wind_generation_MWh", "rrp_AUD_per_MWh", "CostSensitive"],
        ].copy()
        merged = main.merge(reference, on="timestamp", how="inner", validate="one_to_one")
        if len(merged) != 10520:
            raise AssertionError(f"seed {seed}: expected 10520 aligned intervals, got {len(merged)}")
        if not np.allclose(
            merged["actual_wind_generation_MWh"], merged["wind_generation_MWh"], atol=1e-6
        ):
            raise AssertionError(f"seed {seed}: actual wind values do not align")
        merged["seed"] = seed
        frames.append(merged)
        used.append(main_path)
    frame = pd.concat(frames, ignore_index=True).sort_values(["seed", "timestamp"])
    return frame, used


def assign_windows(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    dates = np.array(sorted(frame["timestamp"].dt.normalize().unique()))
    if len(dates) != WINDOW_COUNT * DAYS_PER_WINDOW:
        raise AssertionError(f"expected 220 test dates, got {len(dates)}")
    date_to_window: dict[pd.Timestamp, str] = {}
    definitions: list[dict[str, object]] = []
    for idx in range(WINDOW_COUNT):
        block = dates[idx * DAYS_PER_WINDOW : (idx + 1) * DAYS_PER_WINDOW]
        label = f"W{idx + 1}"
        date_to_window.update({pd.Timestamp(date): label for date in block})
        definitions.append(
            {
                "window": label,
                "start_date": str(pd.Timestamp(block[0]).date()),
                "end_date": str(pd.Timestamp(block[-1]).date()),
                "calendar_days": int(len(block)),
            }
        )
    frame = frame.copy()
    frame["date"] = frame["timestamp"].dt.normalize()
    frame["window"] = frame["date"].map(date_to_window)
    if frame["window"].isna().any():
        raise AssertionError("unassigned test dates")
    return frame, definitions


def main() -> None:
    for directory in [TABLE_DIR, LOSS_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    frame, input_paths = load_frozen_frame()
    frame, definitions = assign_windows(frame)
    seed_rows: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []

    for definition in definitions:
        label = str(definition["window"])
        window_all = frame[frame["window"].eq(label)].copy()
        unique_market = (
            window_all[window_all["seed"].eq(SEEDS[0])][["timestamp", "rrp_AUD_per_MWh"]]
            .sort_values(["rrp_AUD_per_MWh", "timestamp"], key=lambda s: s.abs() if s.name == "rrp_AUD_per_MWh" else s,
                         ascending=[False, True], kind="mergesort")
        )
        trim_count = int(math.ceil(TAIL_FRACTION * len(unique_market)))
        trimmed_timestamps = set(unique_market.head(trim_count)["timestamp"])
        definition["intervals"] = int(len(unique_market))
        definition["tail_trim_count"] = trim_count

        for variant in ["full", "tail_trim_0.5pct"]:
            window = window_all if variant == "full" else window_all[~window_all["timestamp"].isin(trimmed_timestamps)]
            for seed in SEEDS:
                current = window[window["seed"].eq(seed)].copy()
                actual = current["actual_wind_generation_MWh"].to_numpy(float)
                price = current["rrp_AUD_per_MWh"].to_numpy(float)
                main_loss = exposure_loss(actual, current["forecast_2_1"].to_numpy(float), price)
                reference_loss = exposure_loss(actual, current["CostSensitive"].to_numpy(float), price)
                main_total = float(main_loss.sum())
                reference_total = float(reference_loss.sum())
                improvement = reference_total - main_total
                seed_rows.append(
                    {
                        **definition,
                        "variant": variant,
                        "seed": seed,
                        "evaluated_intervals": int(len(current)),
                        "main_loss_AUD": main_total,
                        "reference_loss_AUD": reference_total,
                        "improvement_AUD": improvement,
                        "relative_exposure_loss_reduction_pct": 100.0 * improvement / reference_total,
                    }
                )
                daily = pd.DataFrame(
                    {
                        "date": current["date"].to_numpy(),
                        "main_loss_AUD": main_loss,
                        "reference_loss_AUD": reference_loss,
                    }
                ).groupby("date", as_index=False).sum()
                daily["improvement_AUD"] = daily["reference_loss_AUD"] - daily["main_loss_AUD"]
                daily.insert(0, "seed", seed)
                daily.insert(0, "variant", variant)
                daily.insert(0, "window", label)
                daily_rows.extend(daily.to_dict("records"))

    by_seed = pd.DataFrame(seed_rows)
    daily = pd.DataFrame(daily_rows)
    summary = (
        by_seed.groupby(["window", "start_date", "end_date", "calendar_days", "intervals", "tail_trim_count", "variant"], as_index=False)
        .agg(
            main_loss_mean_AUD=("main_loss_AUD", "mean"),
            main_loss_sd_AUD=("main_loss_AUD", "std"),
            reference_loss_mean_AUD=("reference_loss_AUD", "mean"),
            reference_loss_sd_AUD=("reference_loss_AUD", "std"),
            improvement_mean_AUD=("improvement_AUD", "mean"),
            improvement_sd_AUD=("improvement_AUD", "std"),
            relative_reduction_mean_pct=("relative_exposure_loss_reduction_pct", "mean"),
            relative_reduction_sd_pct=("relative_exposure_loss_reduction_pct", "std"),
        )
    )

    stats_rows: list[dict[str, object]] = []
    for (window, variant), current in daily.groupby(["window", "variant"], sort=True):
        per_date = current.groupby("date", as_index=False)[["main_loss_AUD", "reference_loss_AUD", "improvement_AUD"]].mean()
        ci_low, ci_high = circular_block_ci(per_date["improvement_AUD"].to_numpy(float))
        stats_rows.append(
            {
                "window": window,
                "variant": variant,
                "calendar_days": int(len(per_date)),
                "seeds_averaged": len(SEEDS),
                "mean_daily_improvement_AUD": float(per_date["improvement_AUD"].mean()),
                "median_daily_improvement_AUD": float(per_date["improvement_AUD"].median()),
                "win_rate_pct": float(100.0 * (per_date["improvement_AUD"] > 0).mean()),
                "block_bootstrap_95ci_low_AUD": ci_low,
                "block_bootstrap_95ci_high_AUD": ci_high,
                "block_length_days": BLOCK_DAYS,
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            }
        )
    stats = pd.DataFrame(stats_rows)

    full = summary[summary["variant"].eq("full")].copy()
    trimmed = summary[summary["variant"].eq("tail_trim_0.5pct")].copy()
    positive_full = int((full["relative_reduction_mean_pct"] > 0).sum())
    positive_trimmed = int((trimmed["relative_reduction_mean_pct"] > 0).sum())
    positive_improvements = full["improvement_mean_AUD"].clip(lower=0.0)
    max_share = float(positive_improvements.max() / positive_improvements.sum()) if positive_improvements.sum() > 0 else 1.0
    checks = {
        "positive_full_windows_at_least_3_of_4": positive_full >= 3,
        "positive_tail_trimmed_windows_at_least_3_of_4": positive_trimmed >= 3,
        "single_window_positive_improvement_share_at_most_0.80": max_share <= 0.80,
    }
    passed = all(checks.values())
    decision = {
        "gate": "E2a",
        "status": "passed" if passed else "failed",
        "positive_full_windows": positive_full,
        "positive_tail_trimmed_windows": positive_trimmed,
        "maximum_single_window_share_of_positive_improvement": max_share,
        "checks": checks,
        "next_step": "design_Gate_E2b" if passed else "retain_event_conditional_claim_and_stop_scope_expansion",
    }

    by_seed_path = TABLE_DIR / "gateE2a_temporal_windows_by_seed.csv"
    summary_path = TABLE_DIR / "gateE2a_temporal_windows_summary.csv"
    stats_path = TABLE_DIR / "gateE2a_temporal_windows_daily_statistics.csv"
    daily_path = LOSS_DIR / "gateE2a_temporal_windows_daily_losses.csv"
    decision_path = TABLE_DIR / "gateE2a_decision.json"
    by_seed.to_csv(by_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    stats.to_csv(stats_path, index=False)
    daily.to_csv(daily_path, index=False)
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")

    locked_path = TABLE_DIR / "notrust_main_economic_by_seed.csv"
    locked = pd.read_csv(locked_path)
    locked = locked[locked["penalty_ratio"].eq("2:1")].set_index("seed")
    reconstructed = by_seed[by_seed["variant"].eq("full")].groupby("seed")[["main_loss_AUD", "reference_loss_AUD"]].sum()
    main_difference = reconstructed["main_loss_AUD"] - locked["TEL_AUD_equivalent"]
    reference_difference = reconstructed["reference_loss_AUD"] - locked["cost_sensitive_TEL_AUD_equivalent"]
    max_absolute_difference = float(max(main_difference.abs().max(), reference_difference.abs().max()))
    max_relative_difference = float(
        max(
            (main_difference.abs() / locked["TEL_AUD_equivalent"]).max(),
            (reference_difference.abs() / locked["cost_sensitive_TEL_AUD_equivalent"]).max(),
        )
    )
    if max_relative_difference > 1e-4:
        raise AssertionError("window totals do not close to the frozen primary totals")
    input_paths.append(locked_path)

    manifest = {
        "gate": "E2a blocked temporal-window robustness",
        "created": "2026-08-24",
        "protocol_config": "configs/provenance/experiment_gateE2a_temporal_windows.yaml",
        "model_refit": False,
        "test_outcome_used_to_define_windows": False,
        "window_definitions": definitions,
        "numerical_closure": {
            "maximum_absolute_difference_AUD": max_absolute_difference,
            "maximum_relative_difference": max_relative_difference,
            "tolerance": 1e-4,
            "explanation": "sub-AUD-to-100-AUD scale differences arise from decimal precision in frozen exported interval forecasts",
        },
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
        "outputs": [
            str(path.relative_to(ROOT))
            for path in [by_seed_path, summary_path, stats_path, daily_path, decision_path]
        ],
        "decision": decision,
    }
    (REPRO_DIR / "gateE2a_temporal_windows_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
