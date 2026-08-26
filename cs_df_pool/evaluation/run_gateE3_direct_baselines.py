#!/usr/bin/env python3
"""Gate E3: leakage-safe direct decision baselines for VIC and NSW.

The baselines use exactly the chronological validation-tune partition used by
CS-DF-Pool.  U-RQ applies the ordinary residual quantile implied by asymmetric
absolute loss.  PW-RQ applies the corresponding validation-price-weighted
residual quantile and is therefore a direct decision-focused comparator for
the frozen exposure-loss proxy.  Test-period prices are used only after every
decision has been frozen.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cs_df_pool.decision.df_pool import economic_loss


SEEDS = [17, 23, 31]
RATIOS = [(1, 1), (2, 1), (3, 1), (1, 2), (1, 3)]
TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
TUNE_FRACTION = 0.70


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    ordered_values = values[order]
    cumulative = np.cumsum(weights[order])
    index = min(int(np.searchsorted(cumulative, quantile * cumulative[-1], side="left")), len(values) - 1)
    return float(ordered_values[index])


def block_bootstrap_ci(values: np.ndarray, block_days: int = 7,
                       repetitions: int = 5000, seed: int = 20260824):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    blocks = int(np.ceil(n / block_days))
    starts = rng.integers(0, n, size=(repetitions, blocks))
    offsets = np.arange(block_days)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = indices.reshape(repetitions, -1)[:, :n]
    return np.quantile(values[samples].mean(axis=1), [0.025, 0.975])


def region_inputs(region: str, seed: int):
    data_path = ROOT / "data" / "processed" / f"{region}_NEM_30min_2017-2021.csv"
    market = pd.read_csv(data_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    validation = market[(market["timestamp"] >= TRAIN_END) & (market["timestamp"] < VAL_END)].reset_index(drop=True)
    test = market[market["timestamp"] >= VAL_END].reset_index(drop=True)
    if region == "VIC":
        val_pred_path = ROOT / "results" / "predictions" / f"tcn_seed{seed}_validation.csv"
        test_pred_path = ROOT / "results" / "predictions" / f"adaptive_tcn_seed{seed}_test.csv"
    else:
        base = ROOT / "results" / "gateC_nsw" / "predictions"
        val_pred_path = base / f"TCN_CQR_seed{seed}_validation.csv"
        test_pred_path = base / f"TCN_CQR_seed{seed}_test.csv"
    val_pred = pd.read_csv(val_pred_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    test_pred = pd.read_csv(test_pred_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if not val_pred["timestamp"].equals(validation["timestamp"]):
        raise AssertionError(f"{region} validation timestamps are not aligned")
    if not test_pred["timestamp"].equals(test["timestamp"]):
        raise AssertionError(f"{region} test timestamps are not aligned")
    tune_size = int(round(TUNE_FRACTION * len(validation)))
    return data_path, validation, test, val_pred, test_pred, tune_size


def main() -> None:
    table_dir = ROOT / "results" / "tables"
    loss_dir = ROOT / "results" / "economic_losses"
    repro_dir = ROOT / "results" / "reproducibility"
    for directory in (table_dir, loss_dir, repro_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows, daily_rows, parameter_rows = [], [], []
    input_hashes = {}
    for region in ("VIC", "NSW"):
        for seed in SEEDS:
            data_path, validation, test, val_pred, test_pred, tune_size = region_inputs(region, seed)
            input_hashes[str(data_path.relative_to(ROOT))] = sha256(data_path)
            actual_val = np.maximum(validation["wind_generation_MWh"].to_numpy(float), 0.0)[:tune_size]
            price_val = validation["rrp_AUD_per_MWh"].to_numpy(float)[:tune_size]
            residual = actual_val - val_pred["q50"].to_numpy(float)[:tune_size]
            actual_test = np.maximum(test["wind_generation_MWh"].to_numpy(float), 0.0)
            price_test = test["rrp_AUD_per_MWh"].to_numpy(float)
            base_test = test_pred["q50"].to_numpy(float)
            dates = test["timestamp"].dt.floor("D")

            for under, over in RATIOS:
                tau = under / (under + over)
                shifts = {
                    "U-RQ--TCN": float(np.quantile(residual, tau)),
                    "PW-RQ--TCN": weighted_quantile(residual, tau, np.maximum(np.abs(price_val), 1.0)),
                }
                for method, shift in shifts.items():
                    forecast = np.maximum(base_test + shift, 0.0)
                    loss = economic_loss(actual_test, forecast, price_test, under, over)
                    daily = pd.DataFrame({"date": dates, "loss": loss}).groupby("date", as_index=False)["loss"].sum()
                    ratio = f"{under}:{over}"
                    rows.append({
                        "region": region, "seed": seed, "method": method,
                        "penalty_ratio": ratio, "under_penalty": under,
                        "over_penalty": over, "shift_MWh": shift,
                        "TEL_AUD": float(loss.sum()), "n_validation_tune": tune_size,
                        "n_test_intervals": len(test),
                    })
                    for date, value in daily.itertuples(index=False):
                        daily_rows.append({"region": region, "seed": seed, "method": method,
                                           "penalty_ratio": ratio, "date": date,
                                           "daily_loss_AUD": float(value)})
                parameter_rows.append({
                    "region": region, "seed": seed, "penalty_ratio": f"{under}:{over}",
                    "tau": tau, "unweighted_shift_MWh": shifts["U-RQ--TCN"],
                    "price_weighted_shift_MWh": shifts["PW-RQ--TCN"],
                    "validation_partition": "chronological first 70% (validation-tune)",
                    "validation_price_weight": "max(abs(RRP), 1)",
                })

    raw = pd.DataFrame(rows)
    daily = pd.DataFrame(daily_rows)
    raw.to_csv(table_dir / "gateE3_direct_baselines_by_seed.csv", index=False)
    daily.to_csv(loss_dir / "gateE3_direct_baselines_daily_losses.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(table_dir / "gateE3_direct_baseline_parameters.csv", index=False)
    summary = raw.groupby(["region", "method", "penalty_ratio"], as_index=False).agg(
        TEL_mean_AUD=("TEL_AUD", "mean"), TEL_sd_AUD=("TEL_AUD", "std"),
        shift_mean_MWh=("shift_MWh", "mean"), shift_sd_MWh=("shift_MWh", "std"),
        n_seeds=("seed", "nunique"),
    )
    summary.to_csv(table_dir / "gateE3_direct_baselines_summary.csv", index=False)

    statistics = []
    for region in ("VIC", "NSW"):
        reference = daily[(daily["region"].eq(region)) & daily["penalty_ratio"].eq("2:1")]
        if region == "VIC":
            main_daily = pd.read_csv(loss_dir / "notrust_main_daily_losses.csv", parse_dates=["date"])
            main_daily = main_daily[main_daily["penalty_ratio"].eq("2:1")]
            main_series = main_daily.groupby("date")["daily_loss_AUD_equivalent"].mean()
        else:
            main_daily = pd.read_csv(ROOT / "results" / "gateC_nsw" / "gateC_nsw_daily_losses.csv",
                                     parse_dates=["date"])
            main_daily = main_daily[main_daily["method"].eq("CS_DFPool")]
            main_series = main_daily.groupby("date")["loss_AUD_equivalent"].mean()
        for method in ("U-RQ--TCN", "PW-RQ--TCN"):
            baseline_series = reference[reference["method"].eq(method)].groupby("date")["daily_loss_AUD"].mean()
            aligned = pd.concat([main_series.rename("main"), baseline_series.rename("baseline")], axis=1).dropna()
            improvement = aligned["baseline"].to_numpy() - aligned["main"].to_numpy()
            ci_low, ci_high = block_bootstrap_ci(improvement)
            statistics.append({
                "region": region, "comparison": f"CS-DF-Pool vs {method}",
                "penalty_ratio": "2:1", "n_calendar_days": len(improvement),
                "mean_daily_improvement_AUD": float(improvement.mean()),
                "median_daily_improvement_AUD": float(np.median(improvement)),
                "win_rate": float(np.mean(improvement > 0)),
                "wilcoxon_p": float(wilcoxon(improvement).pvalue),
                "block_bootstrap_ci_low_AUD": float(ci_low),
                "block_bootstrap_ci_high_AUD": float(ci_high),
                "block_days": 7, "bootstrap_repetitions": 5000,
            })
    pd.DataFrame(statistics).to_csv(table_dir / "gateE3_direct_baseline_statistics.csv", index=False)
    manifest = {
        "gate": "E3 direct decision baseline audit",
        "methods": {
            "U-RQ--TCN": "TCN median plus unweighted validation-tune residual quantile",
            "PW-RQ--TCN": "TCN median plus validation-price-weighted validation-tune residual quantile",
        },
        "information_boundary": "No test price enters a forecast; realized test RRP is read only for ex-post loss.",
        "seeds": SEEDS, "ratios": [f"{u}:{o}" for u, o in RATIOS],
        "input_sha256": input_hashes,
        "outputs": [
            "results/tables/gateE3_direct_baselines_by_seed.csv",
            "results/tables/gateE3_direct_baselines_summary.csv",
            "results/tables/gateE3_direct_baseline_parameters.csv",
            "results/tables/gateE3_direct_baseline_statistics.csv",
            "results/economic_losses/gateE3_direct_baselines_daily_losses.csv",
        ],
    }
    (repro_dir / "gateE3_direct_baselines_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
