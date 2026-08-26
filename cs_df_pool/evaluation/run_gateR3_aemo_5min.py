#!/usr/bin/env python3
"""R3 post-2021 five-minute VIC robustness experiment.

The two-component robustness variant of CS--DF-Pool is refitted on official
AEMO 2024 data.
The target and loss are evaluated every five minutes. The causal input retains
a seven-day span sampled at 30-minute intervals, and rolling CQR retains a
fourteen-day window at five-minute resolution.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
FORECASTING = ROOT / "cs_df_pool" / "forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FORECASTING))

from cs_df_pool.forecasting import train_gate2 as base
from cs_df_pool.forecasting import compare_gate2_models as models
from cs_df_pool.decision.df_pool import economic_loss, metrics, nonconformity, pool_quantiles, rolling_cqr
from cs_df_pool.evaluation.workflow_utils import fit_weights, shifted_interval

DATA = ROOT / "data" / "processed" / "VIC_NEM_5min_2024.csv"
OUT = ROOT / "results" / "gateR3_5min"
PRED = OUT / "predictions"
TABLE = OUT / "tables"
REPRO = OUT / "reproducibility"
SEEDS = [17, 23, 31]
FEATURES = ["wind_generation_MWh", "rrp_AUD_per_MWh", "total_demand_MWh",
            "solar_generation_MWh", "rooftop_pv_MWh"]
RAW_CONTEXT = 7 * 24 * 12
MODEL_CONTEXT = 7 * 24 * 2
CQR_WINDOW = 14 * 24 * 12
TRAIN_END = pd.Timestamp("2024-09-01 00:00:00")
VAL_END = pd.Timestamp("2024-11-01 00:00:00")
NOMINAL = 0.80
TAU = 2 / 3
BLOCK_LENGTHS = (3, 7, 14)
METHOD_NAME = "TwoComponent_CS_DFPool_5min"


class LazyWindowDataset(Dataset):
    def __init__(self, features: np.ndarray, target: np.ndarray,
                 indices: np.ndarray, context: int):
        self.features = torch.from_numpy(features)
        self.target = torch.from_numpy(target)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.context = context

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        target_index = int(self.indices[item])
        # Preserve a seven-day causal span while sampling one observation from
        # each completed 30-minute block. The target and evaluation remain at
        # five-minute resolution.
        window = self.features[target_index - self.context:target_index:6]
        if len(window) != MODEL_CONTEXT:
            raise AssertionError(f"Expected {MODEL_CONTEXT} sampled steps, found {len(window)}")
        return window, self.target[target_index]


def prepare():
    frame = pd.read_csv(DATA, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    base.FEATURE_COLS = FEATURES
    base.TARGET_COL = "wind_generation_MWh"
    base.REPRO_DIR = REPRO
    models.REPRO_DIR = REPRO
    usable = np.arange(RAW_CONTEXT, len(frame), dtype=np.int64)
    timestamp = frame["timestamp"].to_numpy()
    train_idx = usable[timestamp[usable] < TRAIN_END]
    val_idx = usable[(timestamp[usable] >= TRAIN_END) & (timestamp[usable] < VAL_END)]
    # AEMO timestamps denote interval endings. Excluding the boundary endpoint
    # yields complete five-minute delivery intervals from 1 Nov to 31 Dec.
    test_idx = usable[timestamp[usable] > VAL_END]
    tune_n = int(round(0.70 * len(val_idx)))
    tune_idx, cal_idx = val_idx[:tune_n], val_idx[tune_n:]
    stats = base.standard_stats(frame, frame["timestamp"] < TRAIN_END)
    features, target = base.scale_arrays(frame, stats)
    datasets = {
        "train": LazyWindowDataset(features, target, train_idx, RAW_CONTEXT),
        "tune": LazyWindowDataset(features, target, tune_idx, RAW_CONTEXT),
        "validation": LazyWindowDataset(features, target, val_idx, RAW_CONTEXT),
        "test": LazyWindowDataset(features, target, test_idx, RAW_CONTEXT),
    }
    return frame, stats, datasets, {"train": train_idx, "validation": val_idx,
                                    "tune": tune_idx, "calibration": cal_idx,
                                    "test": test_idx}


def args(kind: str) -> SimpleNamespace:
    common = dict(context=MODEL_CONTEXT, lr=1e-3, weight_decay=1e-4, lr_patience=4,
                  grad_clip=1.0, min_delta=1e-4, early_stopping_patience=8)
    if kind == "TCN":
        return SimpleNamespace(**common, batch_size=1024, max_epochs=60,
                               channels=32, levels=6, kernel_size=3, dropout=0.1)
    return SimpleNamespace(**common, batch_size=256, max_epochs=50)


def patch_model(name: str, context: int) -> torch.nn.Module:
    if name != "PatchTST_lite":
        raise ValueError(name)
    return models.QuantilePatchTST(
        input_dim=len(FEATURES), context=context, d_model=64, heads=4,
        layers=2, feedforward_dim=128, patch_length=16, stride=8, dropout=0.1,
    )


def predict(model: torch.nn.Module, dataset: Dataset, batch_size: int,
            seed: int, device: torch.device, stats: dict) -> np.ndarray:
    return base.predict_model(
        model, base.make_loader(dataset, batch_size, False, seed), device,
        stats["target"]["mean"], stats["target"]["std"],
    )


def block_ci(values: np.ndarray, repetitions: int = 5000,
             block_days: int = 7, seed: int = 20260825) -> Tuple[float, float]:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks = int(np.ceil(n / block_days))
    starts = rng.integers(0, n, size=(repetitions, blocks))
    offsets = np.arange(block_days)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = indices.reshape(repetitions, -1)[:, :n]
    return tuple(np.quantile(values[samples].mean(axis=1), [0.025, 0.975]))


def main() -> None:
    for directory in (PRED, TABLE, REPRO):
        directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    frame, stats, datasets, indices = prepare()
    device = models.choose_device("auto")
    models.make_model = patch_model
    y_val = np.maximum(frame.loc[indices["validation"], "wind_generation_MWh"].to_numpy(float), 0.0)
    p_val = frame.loc[indices["validation"], "rrp_AUD_per_MWh"].to_numpy(float)
    y_test = np.maximum(frame.loc[indices["test"], "wind_generation_MWh"].to_numpy(float), 0.0)
    p_test = frame.loc[indices["test"], "rrp_AUD_per_MWh"].to_numpy(float)
    ts_test = frame.loc[indices["test"], "timestamp"].reset_index(drop=True)
    tune_n = len(indices["tune"])
    summary: List[dict] = []
    daily_rows: List[dict] = []
    metric_rows: List[dict] = []
    weight_rows: List[dict] = []

    for seed in SEEDS:
        tcn_path = REPRO / f"tcn_gate2_cqr_seed{seed}.pt"
        if tcn_path.exists():
            print(f"R3 seed {seed}: loading fitted TCN", flush=True)
            checkpoint = torch.load(tcn_path, map_location=device, weights_only=False)
            tcn = base.QuantileTCN(input_dim=len(FEATURES), channels=32, levels=6,
                                   kernel_size=3, dropout=0.1).to(device)
            tcn.load_state_dict(checkpoint["state_dict"])
            tcn_record = {"seed": seed, "best_epoch": checkpoint["best_epoch"],
                          "best_val_pinball_scaled": checkpoint["best_val_pinball_scaled"],
                          "checkpoint": str(tcn_path)}
        else:
            print(f"R3 seed {seed}: TCN", flush=True)
            tcn, tcn_record = base.train_tcn(
                datasets["train"], datasets["tune"], None, None,
                indices["train"], indices["tune"], stats, seed, args("TCN"), device,
            )
        patch_path = REPRO / f"gate2_screen_PatchTST_lite_seed{seed}.pt"
        if patch_path.exists():
            print(f"R3 seed {seed}: loading fitted PatchTST-lite", flush=True)
            checkpoint = torch.load(patch_path, map_location=device, weights_only=False)
            patch = patch_model("PatchTST_lite", MODEL_CONTEXT).to(device)
            patch.load_state_dict(checkpoint["state_dict"])
            patch_record = {"model": "PatchTST_lite", "seed": seed,
                            "best_epoch": checkpoint["best_epoch"],
                            "best_val_pinball_scaled": checkpoint["best_val_pinball_scaled"],
                            "checkpoint": str(patch_path)}
        else:
            print(f"R3 seed {seed}: PatchTST-lite", flush=True)
            patch, patch_record = models.train_model(
                "PatchTST_lite", datasets["train"], datasets["tune"],
                args("Patch"), seed, device,
            )
        raw = {}
        for split in ("validation", "test"):
            raw[("TCN", split)] = predict(tcn, datasets[split], 1024, seed, device, stats)
            raw[("PatchTST_lite", split)] = predict(patch, datasets[split], 256, seed, device, stats)
        component_val = np.stack([raw[("TCN", "validation")], raw[("PatchTST_lite", "validation")]], axis=1)
        component_test = np.stack([raw[("TCN", "test")], raw[("PatchTST_lite", "test")]], axis=1)
        fit = fit_weights(component_val[:tune_n], y_val[:tune_n], p_val[:tune_n],
                          economic_coef=1.0, pinball_coef=0.20,
                          trust_coef=0.0, trust_radius=None)
        weights = np.asarray(fit["weights"], float)
        pool_val = pool_quantiles(component_val, weights)
        pool_test = pool_quantiles(component_test, weights)
        initial_scores = nonconformity(y_val[:tune_n], pool_val[:tune_n])
        _, _ = rolling_cqr(pool_val[tune_n:], y_val[tune_n:], initial_scores, CQR_WINDOW, NOMINAL)
        calibration_scores = nonconformity(y_val[tune_n:], pool_val[tune_n:])
        calibrated, _ = rolling_cqr(pool_test, y_test, calibration_scores, CQR_WINDOW, NOMINAL)
        delta = float(np.quantile(y_val[:tune_n] - raw[("TCN", "validation")][:tune_n, 1], TAU))
        proposed = shifted_interval(calibrated, delta)

        tcn_calibration_scores = nonconformity(y_val, raw[("TCN", "validation")])
        tcn_calibrated, _ = rolling_cqr(
            raw[("TCN", "test")], y_test, tcn_calibration_scores, CQR_WINDOW, NOMINAL,
        )
        baseline_delta = float(np.quantile(y_val - raw[("TCN", "validation")][:, 1], TAU))
        baseline = shifted_interval(tcn_calibrated, baseline_delta)
        proposed_loss = economic_loss(y_test, proposed[:, 1], p_test, 2, 1)
        baseline_loss = economic_loss(y_test, baseline[:, 1], p_test, 2, 1)
        reduction = 100 * (1 - proposed_loss.sum() / baseline_loss.sum())
        cutoff = np.quantile(np.abs(p_test), 0.995)
        ordinary = np.abs(p_test) < cutoff
        tail_reduction = 100 * (1 - proposed_loss[ordinary].sum() / baseline_loss[ordinary].sum())
        summary.append({
            "seed": seed, "method": METHOD_NAME, "loss_AUD": proposed_loss.sum(),
            "baseline_loss_AUD": baseline_loss.sum(), "relative_reduction_pct": reduction,
            "tail_excluded_relative_reduction_pct": tail_reduction,
            "delta_MWh": delta, "baseline_delta_MWh": baseline_delta,
            "tail_threshold_AUD_per_MWh": cutoff, "test_intervals": len(y_test),
        })
        metric_rows.extend([
            {"seed": seed, "method": METHOD_NAME, **metrics(y_test, proposed)},
            {"seed": seed, "method": "CostSensitive_CQR_TCN_5min", **metrics(y_test, baseline)},
        ])
        for model_name, weight in zip(("CQR_TCN", "Lightweight_PatchTST"), weights):
            weight_rows.append({"seed": seed, "model": model_name, "weight": weight})
        delivery_date = (ts_test - pd.Timedelta(minutes=5)).dt.floor("D")
        daily = pd.DataFrame({"date": delivery_date, "proposed": proposed_loss,
                              "baseline": baseline_loss}).groupby("date").sum()
        for date, row in daily.iterrows():
            daily_rows.append({"seed": seed, "date": date,
                               "proposed_loss_AUD": row["proposed"],
                               "baseline_loss_AUD": row["baseline"]})
        output = pd.DataFrame({"timestamp": ts_test, "actual_MWh": y_test,
                               "q10": proposed[:, 0], "decision_MWh": proposed[:, 1],
                               "q90": proposed[:, 2], "baseline_decision_MWh": baseline[:, 1],
                               "RRP_AUD_per_MWh": p_test})
        output.to_csv(PRED / f"gateR3_seed{seed}_test.csv", index=False, float_format="%.10g")
        (REPRO / f"gateR3_seed{seed}_records.json").write_text(json.dumps({
            "TCN": tcn_record, "PatchTST_lite": patch_record,
            "weights": weights.tolist(), "delta_MWh": delta,
        }, indent=2), encoding="utf-8")

    by_seed = pd.DataFrame(summary)
    daily = pd.DataFrame(daily_rows)
    aggregated = by_seed.agg({
        "loss_AUD": ["mean", "std"], "baseline_loss_AUD": ["mean", "std"],
        "relative_reduction_pct": ["mean", "std"],
        "tail_excluded_relative_reduction_pct": ["mean", "std"],
    })
    day = daily.groupby("date")[["proposed_loss_AUD", "baseline_loss_AUD"]].mean()
    improvement = day["baseline_loss_AUD"] - day["proposed_loss_AUD"]
    _, p_value = wilcoxon(improvement, alternative="two-sided", zero_method="wilcox")
    block_rows = []
    for block_days in BLOCK_LENGTHS:
        low, high = block_ci(improvement.to_numpy(), block_days=block_days)
        block_rows.append({
            "comparison": f"{METHOD_NAME} vs CostSensitive_CQR_TCN_5min",
            "block_length_days": block_days,
            "bootstrap_repetitions": 5000,
            "n_calendar_days": len(day),
            "mean_improvement_AUD": improvement.mean(),
            "block_bootstrap_95ci_low_AUD": low,
            "block_bootstrap_95ci_high_AUD": high,
            "prespecified_primary": block_days == 7,
        })
    block_sensitivity = pd.DataFrame(block_rows)
    primary_ci = block_sensitivity.loc[block_sensitivity["prespecified_primary"]].iloc[0]
    statistics = pd.DataFrame([{
        "n_calendar_days": len(day), "n_seeds_averaged": len(SEEDS),
        "mean_daily_improvement_AUD": improvement.mean(),
        "median_daily_improvement_AUD": improvement.median(),
        "win_rate": (improvement > 0).mean(), "wilcoxon_p_value": p_value,
        "block_bootstrap_95ci_low": primary_ci["block_bootstrap_95ci_low_AUD"],
        "block_bootstrap_95ci_high": primary_ci["block_bootstrap_95ci_high_AUD"],
        "block_length_days": 7, "bootstrap_repetitions": 5000,
    }])
    summary_out = pd.DataFrame([{
        "loss_mean_AUD": by_seed["loss_AUD"].mean(), "loss_sd_AUD": by_seed["loss_AUD"].std(),
        "baseline_loss_mean_AUD": by_seed["baseline_loss_AUD"].mean(),
        "baseline_loss_sd_AUD": by_seed["baseline_loss_AUD"].std(),
        "relative_reduction_mean_pct": by_seed["relative_reduction_pct"].mean(),
        "relative_reduction_sd_pct": by_seed["relative_reduction_pct"].std(),
        "tail_excluded_reduction_mean_pct": by_seed["tail_excluded_relative_reduction_pct"].mean(),
        "tail_excluded_reduction_sd_pct": by_seed["tail_excluded_relative_reduction_pct"].std(),
        "n_seeds": len(SEEDS), "n_test_intervals": len(y_test), "n_test_days": len(day),
    }])
    by_seed.to_csv(TABLE / "gateR3_5min_by_seed.csv", index=False)
    summary_out.to_csv(TABLE / "gateR3_5min_summary.csv", index=False)
    statistics.to_csv(TABLE / "gateR3_5min_statistics.csv", index=False)
    block_sensitivity.to_csv(TABLE / "gateR3_5min_block_bootstrap_sensitivity.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(TABLE / "gateR3_5min_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(TABLE / "gateR3_5min_weights.csv", index=False)
    daily.to_csv(TABLE / "gateR3_5min_daily_losses.csv", index=False)
    manifest = {
        "status": "complete", "gate": "R3", "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "period": "2024", "region": "VIC1", "resolution_minutes": 5,
        "splits": {"train_end_exclusive": str(TRAIN_END), "validation_end_exclusive": str(VAL_END)},
        "raw_context_steps": RAW_CONTEXT, "model_input_steps": MODEL_CONTEXT,
        "context_days": 7, "input_sampling_minutes": 30,
        "target_resolution_minutes": 5, "rolling_cqr_steps": CQR_WINDOW,
        "rolling_cqr_days": 14, "seeds": SEEDS, "models": ["CQR_TCN", "Lightweight_PatchTST"],
        "method_scope": "two-component robustness variant; not the full six-component historical model bank",
        "block_bootstrap_days": list(BLOCK_LENGTHS),
        "primary_block_bootstrap_days": 7,
        "inference_hierarchy": "seven-day circular block-bootstrap CI is primary; three- and fourteen-day CIs assess block-length sensitivity; Wilcoxon is secondary",
        "rooftop_pv_alignment": "AEMO ROOFTOP_PV_ACTUAL TYPE=MEASUREMENT is reported at 30-minute interval endings and causally forward-filled onto subsequent five-minute feature timestamps until the next release",
        "trust_region_used": False, "test_prices_used_for_parameter_estimation": False,
    }
    (REPRO / "gateR3_5min_experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary_out.to_string(index=False))
    print(statistics.to_string(index=False))


if __name__ == "__main__":
    main()
