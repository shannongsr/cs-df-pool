#!/usr/bin/env python3
"""Machine-learning baselines for the complete Gate 2 comparison matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cs_df_pool.forecasting import train_gate2 as base


ROOT = base.ROOT
RESULTS = ROOT / "results"
PREDICTION_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"
REPRO_DIR = RESULTS / "reproducibility"


def make_tabular_features(df: pd.DataFrame, origin_indices: np.ndarray) -> pd.DataFrame:
    """Create leakage-safe features available at the forecast origin t."""
    values: Dict[str, np.ndarray] = {}
    lag_steps = [0, 1, 2, 3, 6, 12, 24, 48, 96, 336]
    for col in base.FEATURE_COLS:
        series = df[col].to_numpy(dtype=np.float64)
        for lag in lag_steps:
            values[f"{col}_lag{lag}"] = series[origin_indices - lag]
        series_pd = pd.Series(series)
        for window in [6, 48, 336]:
            rolling = series_pd.rolling(window=window, min_periods=window)
            values[f"{col}_rollmean{window}"] = rolling.mean().to_numpy()[origin_indices]
            values[f"{col}_rollstd{window}"] = rolling.std(ddof=0).to_numpy()[origin_indices]
    timestamps = pd.to_datetime(df["timestamp"]).iloc[origin_indices]
    half_hour = timestamps.dt.hour.to_numpy() * 2 + timestamps.dt.minute.to_numpy() // 30
    day_of_week = timestamps.dt.dayofweek.to_numpy()
    values["tod_sin"] = np.sin(2.0 * np.pi * half_hour / 48.0)
    values["tod_cos"] = np.cos(2.0 * np.pi * half_hour / 48.0)
    values["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    values["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    features = pd.DataFrame(values)
    if features.isna().any().any():
        raise ValueError("Tabular feature construction produced missing values")
    return features


def fit_hgb_quantiles(x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame,
                      seed: int, args: argparse.Namespace) -> np.ndarray:
    predictions = []
    for quantile in [0.1, 0.5, 0.9]:
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            learning_rate=args.hgb_learning_rate,
            max_iter=args.hgb_max_iter,
            max_leaf_nodes=args.hgb_max_leaf_nodes,
            min_samples_leaf=args.hgb_min_samples_leaf,
            l2_regularization=args.hgb_l2,
            early_stopping=False,
            random_state=seed,
        )
        model.fit(x_train, y_train)
        predictions.append(model.predict(x_eval))
    return np.column_stack(predictions)


def fit_random_forest(x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame,
                      seed: int, args: argparse.Namespace) -> np.ndarray:
    model = RandomForestRegressor(
        n_estimators=args.rf_trees,
        max_features=args.rf_max_features,
        min_samples_leaf=args.rf_min_samples_leaf,
        n_jobs=min(8, os.cpu_count() or 1),
        random_state=seed,
    )
    model.fit(x_train, y_train)
    point = model.predict(x_eval)
    # A point RF receives an honest split-conformal residual interval later.
    return np.column_stack([point, point, point])


def fit_lightgbm_quantiles(x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame,
                           seed: int, args: argparse.Namespace) -> np.ndarray:
    """Fit three LightGBM quantile regressors with the same tabular information set."""
    predictions = []
    for quantile in [0.1, 0.5, 0.9]:
        model = LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            learning_rate=args.lgbm_learning_rate,
            n_estimators=args.lgbm_n_estimators,
            num_leaves=args.lgbm_num_leaves,
            min_child_samples=args.lgbm_min_child_samples,
            reg_lambda=args.lgbm_reg_lambda,
            subsample=args.lgbm_subsample,
            colsample_bytree=args.lgbm_colsample_bytree,
            subsample_freq=1,
            random_state=seed,
            n_jobs=min(8, os.cpu_count() or 1),
            verbosity=-1,
        )
        model.fit(x_train, y_train)
        predictions.append(model.predict(x_eval))
    return np.column_stack(predictions)


def fit_knn(x_train: pd.DataFrame, y_train: np.ndarray, x_eval: pd.DataFrame,
            seed: int, args: argparse.Namespace) -> np.ndarray:
    """Fit a standardized KNN point forecast and conformalize it later."""
    model = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(
            n_neighbors=args.knn_neighbors,
            weights="distance",
            p=2,
            n_jobs=min(8, os.cpu_count() or 1),
        ),
    )
    model.fit(x_train, y_train)
    point = model.predict(x_eval)
    # A point KNN receives a split-conformal interval using validation scores.
    return np.column_stack([point, point, point])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DATA_PATH)
    parser.add_argument("--calibration-fraction", type=float, default=0.30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--models", nargs="+", default=["HGBQuantile", "RandomForest", "LightGBMQuantile", "KNN"])
    parser.add_argument("--hgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--hgb-max-iter", type=int, default=250)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-min-samples-leaf", type=int, default=40)
    parser.add_argument("--hgb-l2", type=float, default=1.0)
    parser.add_argument("--rf-trees", type=int, default=200)
    parser.add_argument("--rf-max-features", type=float, default=0.7)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=5)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--lgbm-n-estimators", type=int, default=250)
    parser.add_argument("--lgbm-num-leaves", type=int, default=31)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=40)
    parser.add_argument("--lgbm-reg-lambda", type=float, default=1.0)
    parser.add_argument("--lgbm-subsample", type=float, default=0.9)
    parser.add_argument("--lgbm-colsample-bytree", type=float, default=0.8)
    parser.add_argument("--knn-neighbors", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for directory in [PREDICTION_DIR, TABLE_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    df = base.load_data(args.data)
    timestamps = df["timestamp"].to_numpy()
    train_end = pd.Timestamp("2020-04-18 16:30:00")
    val_end = pd.Timestamp("2020-11-23 20:00:00")
    usable = np.arange(336, len(df), dtype=np.int64)
    train_idx = usable[timestamps[usable] < train_end]
    val_idx = usable[(timestamps[usable] >= train_end) & (timestamps[usable] < val_end)]
    test_idx = usable[timestamps[usable] >= val_end]
    cal_size = max(1, int(round(len(val_idx) * args.calibration_fraction)))
    tune_idx = val_idx[:-cal_size]
    cal_idx = val_idx[-cal_size:]
    origin_train = train_idx - 1
    origin_val = val_idx - 1
    origin_cal = cal_idx - 1
    origin_test = test_idx - 1
    x_train = make_tabular_features(df, origin_train)
    x_val = make_tabular_features(df, origin_val)
    x_cal = make_tabular_features(df, origin_cal)
    x_test = make_tabular_features(df, origin_test)
    y_train = df.loc[train_idx, base.TARGET_COL].to_numpy(dtype=np.float64)
    y_cal = df.loc[cal_idx, base.TARGET_COL].to_numpy(dtype=np.float64)
    stats = base.standard_stats(df, timestamps < train_end)
    train_mean = stats["target"]["mean"]
    train_range = stats["target"]["train_range"]

    records: List[Dict[str, object]] = []
    manifests: List[Dict[str, object]] = []
    for model_name in args.models:
        for seed in args.seeds:
            if model_name == "HGBQuantile":
                raw_val = fit_hgb_quantiles(x_train, y_train, x_val, seed, args)
                raw_cal = fit_hgb_quantiles(x_train, y_train, x_cal, seed, args)
                raw_test = fit_hgb_quantiles(x_train, y_train, x_test, seed, args)
            elif model_name == "RandomForest":
                raw_val = fit_random_forest(x_train, y_train, x_val, seed, args)
                raw_cal = fit_random_forest(x_train, y_train, x_cal, seed, args)
                raw_test = fit_random_forest(x_train, y_train, x_test, seed, args)
            elif model_name == "LightGBMQuantile":
                raw_val = fit_lightgbm_quantiles(x_train, y_train, x_val, seed, args)
                raw_cal = fit_lightgbm_quantiles(x_train, y_train, x_cal, seed, args)
                raw_test = fit_lightgbm_quantiles(x_train, y_train, x_test, seed, args)
            elif model_name == "KNN":
                raw_val = fit_knn(x_train, y_train, x_val, seed, args)
                raw_cal = fit_knn(x_train, y_train, x_cal, seed, args)
                raw_test = fit_knn(x_train, y_train, x_test, seed, args)
            else:
                raise ValueError(f"Unknown ML model: {model_name}")
            margin = base.fit_cqr_margin(y_cal, raw_cal)
            calibrated = {
                "validation": base.apply_cqr_margin(raw_val, margin),
                "validation_calibration": base.apply_cqr_margin(raw_cal, margin),
                "test": base.apply_cqr_margin(raw_test, margin),
            }
            raw = {"validation": raw_val, "validation_calibration": raw_cal, "test": raw_test}
            for split, idx in [("validation", val_idx), ("validation_calibration", cal_idx), ("test", test_idx)]:
                actual = df.loc[idx, base.TARGET_COL].to_numpy(dtype=np.float64)
                values = base.metric_values(actual, calibrated[split], train_mean, train_range)
                records.append({"model": model_name, "split": split, "seed": seed,
                                "cqr_margin_MWh": margin, **values})
            for split, idx in [("validation", val_idx), ("test", test_idx)]:
                actual = df.loc[idx, base.TARGET_COL].to_numpy(dtype=np.float64)
                pd.DataFrame({"timestamp": df.loc[idx, "timestamp"].to_numpy(), "split": split,
                              "actual_wind_generation_MWh": actual,
                              "q10": calibrated[split][:, 0], "q50": calibrated[split][:, 1],
                              "q90": calibrated[split][:, 2],
                              "q10_raw": raw[split][:, 0], "q50_raw": raw[split][:, 1],
                              "q90_raw": raw[split][:, 2]}).to_csv(
                                  PREDICTION_DIR / f"{model_name}_seed{seed}_{split}.csv", index=False)
            manifests.append({"model": model_name, "seed": seed, "features": int(x_train.shape[1]),
                              "train_targets": int(len(train_idx)), "calibration_targets": int(len(cal_idx)),
                              "cqr_margin_MWh": float(margin)})

    current = pd.DataFrame(records)
    path = TABLE_DIR / "model_comparison_metrics.csv"
    if path.exists():
        previous = pd.read_csv(path)
        previous = previous[
            ~(
                previous["model"].isin(args.models)
                & previous["seed"].isin(args.seeds)
            )
        ]
        current = pd.concat([previous, current], ignore_index=True)
    current.to_csv(path, index=False)
    current[current["split"].isin(["validation_calibration", "test"])].to_csv(
        TABLE_DIR / "model_comparison_summary.csv", index=False
    )
    manifest = {"protocol": "Gate 2 CQR machine-learning screening", "models": args.models,
                "seeds": args.seeds, "feature_count": int(x_train.shape[1]),
                "lag_steps": [0, 1, 2, 3, 6, 12, 24, 48, 96, 336],
                "rolling_windows": [6, 48, 336],
                "lightgbm": {"objective": "three separate quantile regressors",
                             "n_estimators": args.lgbm_n_estimators,
                             "num_leaves": args.lgbm_num_leaves},
                "knn": {"neighbors": args.knn_neighbors,
                        "weights": "distance",
                        "scaler_fit_on": "training_features_only"},
                "test_tuning": False, "runs": manifests}
    with (REPRO_DIR / "gate2_ml_comparison_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
