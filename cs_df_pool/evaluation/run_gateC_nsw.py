#!/usr/bin/env python3
"""Gate C: external-validity test of the frozen CS--DF-Pool protocol on NSW.

Gate C changes only the region.  It keeps the historical 2017--2021 NEM
period, 30-minute resolution, one-step horizon, chronological split, causal
CQR window, 2:1 economic protocol, and three seeds.  The effective frozen pool
architecture is CQR-TCN plus PatchTST-lite because these are the only two
components with non-zero weights in the locked VIC mainline.  Their NSW
weights are fitted on NSW validation-tune data using the same unconstrained
simplex objective; no test result is used for model or decision fitting.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
FORECASTING_DIR = ROOT / "cs_df_pool" / "forecasting"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(FORECASTING_DIR) not in sys.path:
    sys.path.insert(0, str(FORECASTING_DIR))

from cs_df_pool.forecasting import train_gate2 as tcn_base
from cs_df_pool.forecasting import compare_gate2_models as model_screen

from cs_df_pool.decision.df_pool import (economic_loss, metrics, nonconformity,
                                  pinball_loss, pool_quantiles, rolling_cqr)
from cs_df_pool.evaluation.workflow_utils import shifted_interval


DATA_PATH = ROOT / "data" / "processed" / "NSW_NEM_30min_2017-2021.csv"
GATEC_ROOT = ROOT / "results" / "gateC_nsw"
PREDICTION_DIR = GATEC_ROOT / "predictions"
TABLE_DIR = GATEC_ROOT / "tables"
REPRO_DIR = GATEC_ROOT / "reproducibility"

TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
SEEDS = [17, 23, 31]
CONTEXT = 336
FIXED_WINDOW = 672
NOMINAL = 0.80
METHOD = "CS_DFPool"
COST = "CostSensitive"
TCN = "AdaptiveCQR_TCN"
RATIO = (2, 1)
BLOCK_LENGTH_DAYS = 7
BOOTSTRAP_REPETITIONS = 5000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_args(kind: str) -> SimpleNamespace:
    common = dict(
        context=CONTEXT, lr=1e-3, weight_decay=1e-4, lr_patience=5,
        grad_clip=1.0, min_delta=1e-4, early_stopping_patience=10,
    )
    if kind == "TCN":
        return SimpleNamespace(**common, batch_size=4096, max_epochs=80,
                               channels=32, levels=6, kernel_size=3, dropout=0.1)
    return SimpleNamespace(**common, batch_size=512, max_epochs=60)


def load_nsw() -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = tcn_base.load_data(DATA_PATH)
    timestamp = df["timestamp"]
    diffs = timestamp.diff().dropna()
    checks = {
        "rows": int(len(df)),
        "region": str(df["region"].dropna().unique().tolist()),
        "start": str(timestamp.iloc[0]),
        "end": str(timestamp.iloc[-1]),
        "timestamps_unique": bool(not timestamp.duplicated().any()),
        "timestamps_monotonic": bool(timestamp.is_monotonic_increasing),
        "all_intervals_30_minutes": bool((diffs == pd.Timedelta(minutes=30)).all()),
        "no_missing_values": int(df[tcn_base.FEATURE_COLS].isna().sum().sum()) == 0,
    }
    if not all(v is True for v in checks.values() if isinstance(v, bool)):
        raise AssertionError(f"NSW Gate C checks failed: {checks}")
    if len(df) != 70_128:
        raise AssertionError(f"Unexpected NSW row count: {len(df)}")
    return df, checks


def prepare_datasets(df: pd.DataFrame):
    timestamp_values = df["timestamp"].to_numpy()
    usable = np.arange(CONTEXT, len(df), dtype=np.int64)
    train_idx = usable[timestamp_values[usable] < TRAIN_END]
    val_idx = usable[(timestamp_values[usable] >= TRAIN_END) & (timestamp_values[usable] < VAL_END)]
    test_idx = usable[timestamp_values[usable] >= VAL_END]
    cal_size = int(round(0.30 * len(val_idx)))
    tune_idx = val_idx[:-cal_size]
    cal_idx = val_idx[-cal_size:]
    train_mask = timestamp_values < TRAIN_END
    stats = tcn_base.standard_stats(df, train_mask)
    features, target = tcn_base.scale_arrays(df, stats)
    windows = np.ascontiguousarray(np.moveaxis(
        np.lib.stride_tricks.sliding_window_view(features, CONTEXT, axis=0), 1, 2
    ))
    datasets = {
        "train": tcn_base.WindowDataset(windows, target, train_idx, CONTEXT),
        "tune": tcn_base.WindowDataset(windows, target, tune_idx, CONTEXT),
        "validation": tcn_base.WindowDataset(windows, target, val_idx, CONTEXT),
        "calibration": tcn_base.WindowDataset(windows, target, cal_idx, CONTEXT),
        "test": tcn_base.WindowDataset(windows, target, test_idx, CONTEXT),
    }
    indices = {"train": train_idx, "tune": tune_idx, "validation": val_idx,
               "calibration": cal_idx, "test": test_idx}
    return stats, datasets, indices


def train_and_predict(df: pd.DataFrame, stats: Dict[str, object], datasets: Dict[str, object],
                      indices: Dict[str, np.ndarray], seed: int, model_name: str,
                      device: torch.device) -> Dict[str, np.ndarray]:
    if model_name == "TCN_CQR":
        tcn_base.REPRO_DIR = REPRO_DIR
        model, record = tcn_base.train_tcn(
            datasets["train"], datasets["tune"], None, None,
            indices["train"], indices["tune"], stats, seed, build_args("TCN"), device
        )
        predict = lambda ds: tcn_base.predict_model(
            model, tcn_base.make_loader(ds, 4096, False, seed), device,
            stats["target"]["mean"], stats["target"]["std"]
        )
    else:
        model_screen.REPRO_DIR = REPRO_DIR
        model, record = model_screen.train_model(
            "PatchTST_lite", datasets["train"], datasets["tune"],
            build_args("PatchTST"), seed, device
        )
        predict = lambda ds: tcn_base.predict_model(
            model, tcn_base.make_loader(ds, 512, False, seed), device,
            stats["target"]["mean"], stats["target"]["std"]
        )
    with (REPRO_DIR / f"gateC_{model_name}_seed{seed}_record.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    raw = {split: predict(datasets[split]) for split in ["validation", "test"]}
    return raw


def fit_two_model_weights(components: np.ndarray, actual: np.ndarray,
                          price: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    n_models = components.shape[1]
    anchor = np.zeros(n_models, dtype=np.float64)
    anchor[0] = 1.0
    econ_scale = max(float(economic_loss(actual, components[:, 0, 1], price, 2, 1).mean()), 1e-9)
    pin_scale = max(float(pinball_loss(actual, components[:, 0]).mean()), 1e-9)

    def objective(weights: np.ndarray) -> float:
        pooled = pool_quantiles(components, weights)
        return float(
            economic_loss(actual, pooled[:, 1], price, 2, 1).mean() / econ_scale
            + 0.20 * pinball_loss(actual, pooled).mean() / pin_scale
        )

    result = minimize(
        objective, np.full(n_models, 1.0 / n_models), method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"NSW pool optimization failed: {result.message}")
    weights = np.asarray(result.x, dtype=np.float64)
    weights[np.abs(weights) < 1e-10] = 0.0
    weights /= weights.sum()
    return weights, {"objective": float(objective(weights)), "economic_scale": econ_scale,
                     "pinball_scale": pin_scale}


def block_ci(values: np.ndarray, seed: int = 20260822) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    block_count = int(np.ceil(n / BLOCK_LENGTH_DAYS))
    starts = rng.integers(0, n, size=(BOOTSTRAP_REPETITIONS, block_count))
    offsets = np.arange(BLOCK_LENGTH_DAYS, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = indices.reshape(BOOTSTRAP_REPETITIONS, -1)[:, :n]
    return tuple(np.quantile(values[samples].mean(axis=1), [0.025, 0.975]))


def daily(method: str, seed: int, timestamps: pd.Series, loss: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"method": method, "seed": seed,
                          "date": pd.to_datetime(timestamps).dt.floor("D"),
                          "loss_AUD_equivalent": loss})
    return frame.groupby(["method", "seed", "date"], as_index=False)["loss_AUD_equivalent"].sum()


def paired_row(left: pd.Series, right: pd.Series, comparison: str, subset: str) -> Dict[str, object]:
    improvement = (right - left).to_numpy(dtype=np.float64)
    _, p_value = wilcoxon(improvement, alternative="two-sided", zero_method="wilcox")
    ci_low, ci_high = block_ci(improvement)
    sd = float(np.std(improvement, ddof=1))
    return {
        "comparison": comparison, "subset": subset, "n_calendar_days": len(improvement),
        "mean_improvement_AUD_equivalent": float(improvement.mean()),
        "median_improvement_AUD_equivalent": float(np.median(improvement)),
        "win_rate": float(np.mean(improvement > 0.0)),
        "cohens_dz": float(improvement.mean() / max(sd, 1e-12)),
        "wilcoxon_p": float(p_value), "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high), "block_days": BLOCK_LENGTH_DAYS,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
    }


def main() -> None:
    for directory in [PREDICTION_DIR, TABLE_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = tcn_base.choose_device("auto")
    df, data_checks = load_nsw()
    stats, datasets, indices = prepare_datasets(df)
    y_val = np.maximum(df.loc[indices["validation"], "wind_generation_MWh"].to_numpy(float), 0.0)
    p_val = df.loc[indices["validation"], "rrp_AUD_per_MWh"].to_numpy(float)
    y_test = np.maximum(df.loc[indices["test"], "wind_generation_MWh"].to_numpy(float), 0.0)
    p_test = df.loc[indices["test"], "rrp_AUD_per_MWh"].to_numpy(float)
    timestamps_val = df.loc[indices["validation"], "timestamp"].reset_index(drop=True)
    timestamps_test = df.loc[indices["test"], "timestamp"].reset_index(drop=True)
    tune_size = len(indices["tune"])

    all_daily: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    metric_rows: List[Dict[str, object]] = []
    weight_rows: List[Dict[str, object]] = []
    parameter_rows: List[Dict[str, object]] = []

    for seed in SEEDS:
        raw_tcn = train_and_predict(df, stats, datasets, indices, seed, "TCN_CQR", device)
        raw_patch = train_and_predict(df, stats, datasets, indices, seed, "PatchTST_lite", device)
        for model_name, raw in [("TCN_CQR", raw_tcn), ("PatchTST_lite", raw_patch)]:
            for split, pred in raw.items():
                frame = pd.DataFrame({
                    "timestamp": timestamps_val if split == "validation" else timestamps_test,
                    "split": split, "q10": pred[:, 0], "q50": pred[:, 1], "q90": pred[:, 2],
                })
                frame.to_csv(PREDICTION_DIR / f"{model_name}_seed{seed}_{split}.csv", index=False, float_format="%.10g")

        components_val = np.stack([raw_tcn["validation"], raw_patch["validation"]], axis=1)
        components_test = np.stack([raw_tcn["test"], raw_patch["test"]], axis=1)
        weights, weight_fit = fit_two_model_weights(components_val[:tune_size], y_val[:tune_size], p_val[:tune_size])
        pool_val = pool_quantiles(components_val, weights)
        pool_test = pool_quantiles(components_test, weights)
        initial_scores = nonconformity(y_val[:tune_size], pool_val[:tune_size])
        _, _ = rolling_cqr(pool_val[tune_size:], y_val[tune_size:], initial_scores, FIXED_WINDOW, NOMINAL)
        calibration_scores = nonconformity(y_val[tune_size:], pool_val[tune_size:])
        pool_test_cal, _ = rolling_cqr(pool_test, y_test, calibration_scores, FIXED_WINDOW, NOMINAL)
        pool_val_cal, _ = rolling_cqr(pool_val[tune_size:], y_val[tune_size:], initial_scores, FIXED_WINDOW, NOMINAL)
        delta_main = float(np.quantile(y_val[:tune_size] - raw_tcn["validation"][:tune_size, 1], 2 / 3))
        main_interval = shifted_interval(pool_test_cal, delta_main)

        # Gate 3 strongest baseline: CQR-TCN q50 plus a full-validation
        # CostSensitive residual quantile, with no test-price input.
        tcn_initial = nonconformity(y_val[:tune_size], raw_tcn["validation"][:tune_size])
        tcn_cal_test, _ = rolling_cqr(raw_tcn["test"], y_test,
                                      nonconformity(y_val[tune_size:], raw_tcn["validation"][tune_size:]),
                                      FIXED_WINDOW, NOMINAL)
        cost_delta = float(np.quantile(y_val - raw_tcn["validation"][:, 1], 2 / 3))
        cost_forecast = np.maximum(tcn_cal_test[:, 1] + cost_delta, 0.0)
        tcn_interval = tcn_cal_test

        for method, interval_or_forecast in [
            (METHOD, main_interval), (TCN, tcn_interval),
        ]:
            interval = interval_or_forecast if interval_or_forecast.ndim == 2 else None
            values = metrics(y_test, interval)
            metric_rows.append({"method": method, "seed": seed, "split": "test", **values})
        metric_rows.append({"method": COST, "seed": seed, "split": "test",
                            **metrics(y_test, np.column_stack([tcn_interval[:, 0], cost_forecast, tcn_interval[:, 2]]))})

        main_loss = economic_loss(y_test, main_interval[:, 1], p_test, *RATIO)
        tcn_loss = economic_loss(y_test, tcn_interval[:, 1], p_test, *RATIO)
        cost_loss = economic_loss(y_test, cost_forecast, p_test, *RATIO)
        for method, loss, forecast in [(METHOD, main_loss, main_interval[:, 1]),
                                       (TCN, tcn_loss, tcn_interval[:, 1]),
                                       (COST, cost_loss, cost_forecast)]:
            frame = daily(method, seed, timestamps_test, loss)
            all_daily.append(frame)
            summary_rows.append({"method": method, "seed": seed,
                                 "TEL_AUD_equivalent": float(loss.sum()),
                                 "mean_daily_loss_AUD_equivalent": float(frame["loss_AUD_equivalent"].mean()),
                                 "delta_MWh": delta_main if method == METHOD else cost_delta if method == COST else 0.0})
        for model_name, weight in zip(["TCN_CQR", "PatchTST_lite"], weights):
            weight_rows.append({"seed": seed, "model": model_name, "weight": float(weight)})
        parameter_rows.append({"seed": seed, "delta_main_MWh": delta_main,
                               "cost_sensitive_delta_MWh": cost_delta,
                               "validation_tune_targets": tune_size,
                               **weight_fit})
        pd.DataFrame({
            "timestamp": timestamps_test, "actual_wind_generation_MWh": y_test,
            "q10": main_interval[:, 0], "q50": main_interval[:, 1], "q90": main_interval[:, 2],
            "dfpool_q10": pool_test[:, 0], "dfpool_q50": pool_test[:, 1], "dfpool_q90": pool_test[:, 2],
            "delta_MWh": delta_main, "seed": seed,
        }).to_csv(PREDICTION_DIR / f"CS_DFPool_seed{seed}_test.csv", index=False, float_format="%.10g")

    daily_frame = pd.concat(all_daily, ignore_index=True)
    daily_frame.to_csv(GATEC_ROOT / "gateC_nsw_daily_losses.csv", index=False)
    economic = pd.DataFrame(summary_rows)
    economic.to_csv(TABLE_DIR / "gateC_nsw_economic_by_seed.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(TABLE_DIR / "gateC_nsw_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(TABLE_DIR / "gateC_nsw_weights.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(TABLE_DIR / "gateC_nsw_parameters.csv", index=False)

    pivot = daily_frame.pivot_table(index=["seed", "date"], columns="method", values="loss_AUD_equivalent")
    date_mean = pivot.groupby(level="date").mean()
    statistics = [
        paired_row(date_mean[METHOD], date_mean[COST], f"{METHOD} vs {COST}", "full_test"),
        paired_row(date_mean[METHOD], date_mean[TCN], f"{METHOD} vs {TCN}", "full_test"),
    ]
    threshold = float(np.quantile(np.abs(p_test), 0.995))
    keep = np.abs(p_test) < threshold
    # Rebuild the tail audit from saved prediction files so that the diagnostic
    # is independent from the in-memory training loop.
    trim_rows = []
    for seed in SEEDS:
        tcn_pred = pd.read_csv(PREDICTION_DIR / f"TCN_CQR_seed{seed}_test.csv")
        tcn_val = pd.read_csv(PREDICTION_DIR / f"TCN_CQR_seed{seed}_validation.csv")
        yv_saved = np.maximum(df.loc[indices["validation"], "wind_generation_MWh"].to_numpy(float), 0.0)
        yt_saved = np.maximum(df.loc[indices["test"], "wind_generation_MWh"].to_numpy(float), 0.0)
        main_pred = pd.read_csv(PREDICTION_DIR / f"CS_DFPool_seed{seed}_test.csv")["q50"].to_numpy(float)
        cost_shift = float(np.quantile(yv_saved - tcn_val["q50"].to_numpy(float), 2 / 3))
        cost_pred = np.maximum(tcn_pred["q50"].to_numpy(float) + cost_shift, 0.0)
        method_preds = {METHOD: main_pred, TCN: tcn_pred["q50"].to_numpy(float), COST: cost_pred}
        for method, pred in method_preds.items():
            loss = economic_loss(yt_saved[keep], pred[keep], p_test[keep], *RATIO)
            trim_rows.append(daily(method, seed, timestamps_test[keep], loss))
    trim_daily = pd.concat(trim_rows, ignore_index=True).pivot_table(
        index=["seed", "date"], columns="method", values="loss_AUD_equivalent"
    ).groupby(level="date").mean()
    statistics.extend([
        paired_row(trim_daily[METHOD], trim_daily[COST], f"{METHOD} vs {COST}", "remove_top_0.5pct_abs_RRP"),
        paired_row(trim_daily[METHOD], trim_daily[TCN], f"{METHOD} vs {TCN}", "remove_top_0.5pct_abs_RRP"),
    ])
    pd.DataFrame(statistics).to_csv(TABLE_DIR / "gateC_nsw_statistical_tests.csv", index=False)

    econ_pivot = economic.pivot(index="seed", columns="method", values="TEL_AUD_equivalent")
    evc_by_seed = 100.0 * (1.0 - econ_pivot[METHOD] / econ_pivot[COST])
    trim_pivot = trim_daily
    trim_evc_by_date = 100.0 * (1.0 - trim_pivot[METHOD] / trim_pivot[COST])
    summary = {
        "region": "NSW",
        "main_TEL_mean_million_AUD": float(econ_pivot[METHOD].mean() / 1e6),
        "cost_sensitive_TEL_mean_million_AUD": float(econ_pivot[COST].mean() / 1e6),
        "EVC_mean_pct_vs_CostSensitive": float(evc_by_seed.mean()),
        "EVC_sd_pct_vs_CostSensitive": float(evc_by_seed.std(ddof=1)),
        "tail_threshold_AUD_per_MWh": threshold,
        "tail_removed_intervals": int((~keep).sum()),
        "tail_trim_EVC_mean_pct_vs_CostSensitive": float(trim_evc_by_date.mean()),
        "main_PICP_mean": float(pd.DataFrame(metric_rows).query("method == @METHOD")["PICP"].mean()),
        "cost_PICP_mean": float(pd.DataFrame(metric_rows).query("method == @COST")["PICP"].mean()),
        "main_MAE_mean_MWh": float(pd.DataFrame(metric_rows).query("method == @METHOD")["MAE_MWh"].mean()),
        "cost_MAE_mean_MWh": float(pd.DataFrame(metric_rows).query("method == @COST")["MAE_MWh"].mean()),
    }
    pass_checks = {
        "positive_mean_EVC": bool(summary["EVC_mean_pct_vs_CostSensitive"] > 0.0),
        "positive_tail_trim_EVC": bool(summary["tail_trim_EVC_mean_pct_vs_CostSensitive"] > 0.0),
        "PICP_near_nominal": bool(abs(summary["main_PICP_mean"] - NOMINAL) <= 0.02),
    }
    manifest = {
        "gate": "Gate C",
        "status": "passed_external_validity" if all(pass_checks.values()) else "mixed_external_validity",
        "region": "NSW",
        "scope": {"resolution": "30min", "horizon_steps": 1, "coverage": "2017-07-01 through 2021-06-30", "seeds": SEEDS},
        "data_path": str(DATA_PATH),
        "data_sha256": sha256(DATA_PATH),
        "data_checks": data_checks,
        "method_protocol": "frozen CS--DF-Pool: raw candidate quantiles -> unconstrained simplex DF-Pool -> rolling CQR on the pooled interval -> CostSensitive residual shift on the pooled median",
        "device": str(device),
        "fit_partition": "train for scaling/model fit; validation tune for pool weights and shift; validation calibration for causal CQR; test for ex-post audit only",
        "future_price_used_for_fit": False,
        "summary": summary,
        "pass_checks": pass_checks,
        "outputs": [
            "results/gateC_nsw/predictions/",
            "results/gateC_nsw/tables/gateC_nsw_economic_by_seed.csv",
            "results/gateC_nsw/tables/gateC_nsw_metrics.csv",
            "results/gateC_nsw/tables/gateC_nsw_statistical_tests.csv",
            "results/gateC_nsw/gateC_nsw_daily_losses.csv",
        ],
    }
    (REPRO_DIR / "gateC_nsw_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Gate C NSW summary")
    print(json.dumps(summary, indent=2))
    print("pass_checks", json.dumps(pass_checks, indent=2))
    print(pd.DataFrame(statistics).to_string(index=False))


if __name__ == "__main__":
    main()
