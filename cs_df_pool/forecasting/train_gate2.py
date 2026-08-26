#!/usr/bin/env python3
"""Gate 2: one-step wind forecasting and uncertainty quality validation.

This script keeps the Gate 2 protocol deliberately narrow:
  * Persistence and seasonal-persistence are deterministic baselines.
  * A causal quantile TCN is trained with the configured 336-step context.
  * Standardisation parameters are fit on the training interval only.
  * Validation is used for early stopping/model selection; the test interval
    is evaluated only after the model is frozen.

Outputs are written under ``results/`` and are intended to be consumed by the
separate publication-figure script ``plot_gate2.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"
CONFIG_PATH = ROOT / "configs" / "provenance" / "experiment_vic_gate2_cqr_mps.yaml"
RESULTS = ROOT / "results"
PREDICTION_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"
REPRO_DIR = RESULTS / "reproducibility"


FEATURE_COLS = [
    "wind_generation_MWh",
    "rrp_AUD_per_MWh",
    "total_demand_MWh",
    "solar_generation_MWh",
    "rooftop_pv_MWh",
]
TARGET_COL = "wind_generation_MWh"
QUANTILES = np.asarray([0.1, 0.5, 0.9], dtype=np.float32)
SEASON_NAMES = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    required = ["timestamp", *FEATURE_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def standard_stats(df: pd.DataFrame, train_mask: np.ndarray) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_COLS:
        values = df.loc[train_mask, col].to_numpy(dtype=np.float64)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=0))
        stats[col] = {"mean": mean, "std": max(std, 1e-8)}
    values = df.loc[train_mask, TARGET_COL].to_numpy(dtype=np.float64)
    stats["target"] = {
        "mean": float(np.mean(values)),
        "std": max(float(np.std(values, ddof=0)), 1e-8),
        "train_range": float(np.max(values) - np.min(values)),
    }
    return stats


def scale_arrays(df: pd.DataFrame, stats: Dict[str, Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
    features = np.column_stack([
        (df[col].to_numpy(dtype=np.float32) - stats[col]["mean"]) / stats[col]["std"]
        for col in FEATURE_COLS
    ]).astype(np.float32)
    target = ((df[TARGET_COL].to_numpy(dtype=np.float32) - stats["target"]["mean"])
              / stats["target"]["std"]).astype(np.float32)
    return features, target


class WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, target: np.ndarray, indices: Sequence[int], context: int):
        # Convert the shared NumPy bank once. Returning already-materialised
        # tensors avoids one NumPy-to-Torch conversion per sample per epoch.
        self.windows = torch.from_numpy(windows)
        self.target = torch.from_numpy(target)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.context = context

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        target_idx = int(self.indices[item])
        # The window array is indexed by target_idx-context. It is built once
        # to avoid repeating 336-step NumPy slicing for every mini-batch.
        x = self.windows[target_idx - self.context]
        y = self.target[target_idx]
        return x, y


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=self.padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.padding:
            x = x[..., :-self.padding]
        return x


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.activation(self.conv1(x))
        y = self.dropout(y)
        y = self.activation(self.conv2(y))
        y = self.dropout(y)
        return self.activation(y + residual)


class QuantileTCN(nn.Module):
    def __init__(self, input_dim: int, channels: int = 64, levels: int = 6,
                 kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.input_projection = nn.Conv1d(input_dim, channels, kernel_size=1)
        dilations = [2 ** i for i in range(levels)]
        self.blocks = nn.ModuleList([
            TCNBlock(channels, kernel_size, dilation, dropout) for dilation in dilations
        ])
        self.head = nn.Linear(channels, 3)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dataset layout is [batch, context, feature]; Conv1d expects [batch, feature, context].
        y = x.transpose(1, 2)
        y = self.input_projection(y)
        for block in self.blocks:
            y = block(y)
        raw = self.head(y[..., -1])
        q10 = raw[..., 0:1]
        q50 = q10 + torch.nn.functional.softplus(raw[..., 1:2])
        q90 = q50 + torch.nn.functional.softplus(raw[..., 2:3])
        return torch.cat([q10, q50, q90], dim=-1)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    taus = torch.tensor(QUANTILES, dtype=pred.dtype, device=pred.device).view(1, -1)
    error = target.view(-1, 1) - pred
    return torch.maximum(taus * error, (taus - 1.0) * error).mean()


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=0, pin_memory=False, drop_last=False)


@torch.no_grad()
def predict_model(model: nn.Module, loader: DataLoader, device: torch.device,
                  target_mean: float, target_std: float) -> np.ndarray:
    model.eval()
    output: List[np.ndarray] = []
    for x, _ in loader:
        pred_scaled = model(x.to(device))
        pred = pred_scaled.detach().cpu().numpy() * target_std + target_mean
        output.append(pred)
    return np.vstack(output) if output else np.empty((0, 3), dtype=np.float64)


def train_tcn(train_ds: Dataset, val_ds: Dataset, features: np.ndarray,
              target: np.ndarray, train_indices: np.ndarray, val_indices: np.ndarray,
              stats: Dict[str, Dict[str, float]], seed: int, args: argparse.Namespace,
              device: torch.device) -> Tuple[QuantileTCN, Dict[str, float]]:
    set_seed(seed)
    model = QuantileTCN(input_dim=len(FEATURE_COLS), channels=args.channels,
                        levels=args.levels, kernel_size=args.kernel_size, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-5
    )
    train_loader = make_loader(train_ds, args.batch_size, True, seed)
    val_loader = make_loader(val_ds, args.batch_size, False, seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x.to(device))
            loss = pinball_loss(pred, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                val_pred = model(x.to(device))
                val_losses.append(float(pinball_loss(val_pred, y.to(device)).cpu()))
        train_loss = float(np.mean(losses))
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_pinball_scaled": train_loss,
                        "val_pinball_scaled": val_loss,
                        "learning_rate": float(optimizer.param_groups[0]["lr"])})
        if epoch == 1 or epoch % 5 == 0:
            print(f"  epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_epoch = epoch
            wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if wait >= args.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    checkpoint_path = REPRO_DIR / f"tcn_gate2_cqr_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "seed": seed, "best_epoch": best_epoch,
                "best_val_pinball_scaled": best_val, "config": vars(args)}, checkpoint_path)
    with (REPRO_DIR / f"tcn_gate2_cqr_seed{seed}_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return model, {"seed": seed, "best_epoch": best_epoch,
                   "best_val_pinball_scaled": best_val,
                   "epochs_run": len(history), "checkpoint": str(checkpoint_path)}


def baseline_point(df: pd.DataFrame, indices: np.ndarray, lag: int) -> np.ndarray:
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    point = y[indices - lag]
    return np.clip(point, 0.0, None)


def baseline_interval(df: pd.DataFrame, train_indices: np.ndarray, indices: np.ndarray,
                      lag: int) -> np.ndarray:
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    train_point = np.clip(y[train_indices - lag], 0.0, None)
    train_residual = y[train_indices] - train_point
    residual_q10, residual_q90 = np.quantile(train_residual, [0.1, 0.9])
    point = np.clip(y[indices - lag], 0.0, None)
    q10 = np.clip(point + residual_q10, 0.0, None)
    q90 = np.clip(point + residual_q90, 0.0, None)
    return np.column_stack([np.minimum(q10, point), point, np.maximum(q90, point)])


def fit_cqr_margin(actual: np.ndarray, pred: np.ndarray, nominal_coverage: float = 0.8) -> float:
    """Fit a split-CQR additive interval margin on a validation calibration set."""
    scores = np.maximum.reduce([
        pred[:, 0] - actual,
        actual - pred[:, 2],
        np.zeros(len(actual), dtype=np.float64),
    ])
    ordered = np.sort(scores)
    rank = int(np.ceil((len(ordered) + 1) * nominal_coverage))
    rank = min(max(rank, 1), len(ordered))
    return float(ordered[rank - 1])


def apply_cqr_margin(pred: np.ndarray, margin: float) -> np.ndarray:
    """Apply a frozen CQR margin without using any test observations."""
    calibrated = pred.copy()
    calibrated[:, 0] = calibrated[:, 0] - margin
    calibrated[:, 2] = calibrated[:, 2] + margin
    calibrated[:, 2] = np.maximum(calibrated[:, 2], calibrated[:, 1])
    calibrated[:, 0] = np.minimum(calibrated[:, 0], calibrated[:, 1])
    return calibrated


def metric_values(actual: np.ndarray, pred: np.ndarray, train_mean: float,
                  train_range: float) -> Dict[str, float]:
    point = pred[:, 1]
    error = point - actual
    abs_error = np.abs(error)
    rmse = float(np.sqrt(np.mean(error ** 2)))
    err_q = actual[:, None] - pred
    taus = QUANTILES[None, :]
    pinball = np.maximum(taus * err_q, (taus - 1.0) * err_q)
    coverage = (actual >= pred[:, 0]) & (actual <= pred[:, 2])
    width = np.maximum(pred[:, 2] - pred[:, 0], 0.0)
    return {
        "mae_MWh": float(np.mean(abs_error)),
        "rmse_MWh": rmse,
        "nMAE": float(np.mean(abs_error) / max(abs(train_mean), 1e-8)),
        "nRMSE": float(rmse / max(abs(train_mean), 1e-8)),
        "pinball_loss_MWh": float(np.mean(pinball)),
        "PICP": float(np.mean(coverage)),
        "PINAW": float(np.mean(width) / max(train_range, 1e-8)),
        "nominal_coverage": 0.8,
        "n_samples": int(len(actual)),
    }


def regime_rows(method: str, split: str, actual: np.ndarray, pred: np.ndarray,
                timestamps: pd.Series, lagged_price: np.ndarray,
                train_price: np.ndarray, uncertainty_thresholds: Optional[Tuple[float, float]],
                train_mean: float, train_range: float) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    def add(regime_type: str, regime: str, mask: np.ndarray) -> None:
        if int(mask.sum()) == 0:
            return
        values = metric_values(actual[mask], pred[mask], train_mean, train_range)
        rows.append({"method": method, "split": split, "regime_type": regime_type,
                     "regime": regime, **values})

    add("all", "all", np.ones(len(actual), dtype=bool))
    months = pd.to_datetime(timestamps).dt.month.to_numpy()
    for season in ["DJF", "MAM", "JJA", "SON"]:
        add("season", season, np.asarray([SEASON_NAMES[m] == season for m in months]))
    price_q33, price_q67 = np.quantile(train_price, [1 / 3, 2 / 3])
    price_labels = np.where(lagged_price <= price_q33, "low",
                            np.where(lagged_price <= price_q67, "mid", "high"))
    for label in ["low", "mid", "high"]:
        add("price_regime", label, price_labels == label)
    if uncertainty_thresholds is not None:
        width = pred[:, 2] - pred[:, 0]
        u33, u67 = uncertainty_thresholds
        ulabels = np.where(width <= u33, "low", np.where(width <= u67, "mid", "high"))
        for label in ["low", "mid", "high"]:
            add("uncertainty_regime", label, ulabels == label)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--context", type=int, default=336)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 31])
    parser.add_argument("--calibration-fraction", type=float, default=0.30,
                        help="Chronological tail fraction of validation reserved for CQR calibration.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "mps" or (name == "auto" and torch.backends.mps.is_available()):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if name == "mps":
            raise RuntimeError("MPS was requested but is not available.")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    for directory in [PREDICTION_DIR, TABLE_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = choose_device(args.device)
    print(f"Gate 2 device: {device}")

    df = load_data(args.data)
    timestamps = df["timestamp"]
    train_end = pd.Timestamp("2020-04-18 16:30:00")
    val_end = pd.Timestamp("2020-11-23 20:00:00")
    timestamp_values = timestamps.to_numpy()
    usable_indices = np.arange(args.context, len(df), dtype=np.int64)
    train_indices = usable_indices[timestamp_values[usable_indices] < train_end]
    val_indices = usable_indices[(timestamp_values[usable_indices] >= train_end)
                                 & (timestamp_values[usable_indices] < val_end)]
    test_indices = usable_indices[timestamp_values[usable_indices] >= val_end]
    if not 0.0 < args.calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between 0 and 1")
    calibration_size = max(1, int(round(len(val_indices) * args.calibration_fraction)))
    tune_indices = val_indices[:-calibration_size]
    calibration_indices = val_indices[-calibration_size:]
    train_mask_rows = timestamp_values < train_end
    stats = standard_stats(df, train_mask_rows)
    features, target = scale_arrays(df, stats)
    with (REPRO_DIR / "gate2_scaler_statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    print(f"Rows: {len(df):,}; train/val-tune/val-cal/test targets: {len(train_indices):,}/"
          f"{len(tune_indices):,}/{len(calibration_indices):,}/{len(test_indices):,}")

    # A contiguous float32 window bank is approximately 0.47 GB for this
    # dataset, well within the configured 16 GB machine and much faster than
    # materialising each context window inside Dataset.__getitem__.
    window_view = np.lib.stride_tricks.sliding_window_view(features, args.context, axis=0)
    windows = np.ascontiguousarray(np.moveaxis(window_view, 1, 2))
    train_ds = WindowDataset(windows, target, train_indices, args.context)
    tune_ds = WindowDataset(windows, target, tune_indices, args.context)
    validation_ds = WindowDataset(windows, target, val_indices, args.context)
    calibration_ds = WindowDataset(windows, target, calibration_indices, args.context)
    test_ds = WindowDataset(windows, target, test_indices, args.context)

    # Baselines use residual quantiles fit on the training interval only.
    baseline_raw: Dict[str, Dict[str, np.ndarray]] = {}
    for method, lag in [("Persistence", 1), ("SeasonalPersistence", 48)]:
        baseline_raw[method] = {
            "validation": baseline_interval(df, train_indices, val_indices, lag),
            "validation_calibration": baseline_interval(df, train_indices, calibration_indices, lag),
            "test": baseline_interval(df, train_indices, test_indices, lag),
        }

    tcn_raw: Dict[int, Dict[str, np.ndarray]] = {}
    tcn_train_preds: Dict[int, np.ndarray] = {}
    run_records: List[Dict[str, object]] = []
    for seed in args.seeds:
        print(f"Training quantile TCN seed={seed}")
        model, record = train_tcn(train_ds, tune_ds, features, target, train_indices,
                                  tune_indices, stats, seed, args, device)
        record.update({"tune_validation_targets": int(len(tune_indices)),
                       "calibration_targets": int(len(calibration_indices))})
        run_records.append(record)
        tcn_raw[seed] = {
            "validation": predict_model(model, make_loader(validation_ds, args.batch_size, False, seed),
                                         device, stats["target"]["mean"], stats["target"]["std"]),
            "validation_calibration": predict_model(model, make_loader(calibration_ds, args.batch_size, False, seed),
                                                     device, stats["target"]["mean"], stats["target"]["std"]),
            "test": predict_model(model, make_loader(test_ds, args.batch_size, False, seed),
                                   device, stats["target"]["mean"], stats["target"]["std"]),
        }
        tcn_train_preds[seed] = predict_model(model, make_loader(train_ds, args.batch_size, False, seed),
                                              device, stats["target"]["mean"], stats["target"]["std"])

    primary_seed = args.seeds[0]
    calibration_actual = df.loc[calibration_indices, TARGET_COL].to_numpy(dtype=np.float64)
    calibration_margins: Dict[str, float] = {}
    calibrated_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for method in ["Persistence", "SeasonalPersistence"]:
        margin = fit_cqr_margin(calibration_actual, baseline_raw[method]["validation_calibration"])
        calibration_margins[method] = margin
        calibrated_preds[method] = {
            split: apply_cqr_margin(pred, margin) for split, pred in baseline_raw[method].items()
        }
    for seed in args.seeds:
        key = f"TCN_seed{seed}"
        margin = fit_cqr_margin(calibration_actual, tcn_raw[seed]["validation_calibration"])
        calibration_margins[key] = margin
        calibrated_preds[key] = {
            split: apply_cqr_margin(pred, margin) for split, pred in tcn_raw[seed].items()
        }

    primary_train_width = tcn_train_preds[primary_seed][:, 2] - tcn_train_preds[primary_seed][:, 0]
    primary_train_width = primary_train_width + 2.0 * calibration_margins[f"TCN_seed{primary_seed}"]
    uncertainty_thresholds = tuple(np.quantile(primary_train_width, [1 / 3, 2 / 3]).tolist())
    train_price = df.loc[train_mask_rows, "rrp_AUD_per_MWh"].to_numpy(dtype=np.float64)
    train_mean = stats["target"]["mean"]
    train_range = stats["target"]["train_range"]

    metric_records: List[Dict[str, object]] = []
    calibration_records: List[Dict[str, object]] = []
    combined = []
    evaluation_sets = [
        ("validation", val_indices),
        ("validation_calibration", calibration_indices),
        ("test", test_indices),
    ]
    combined = []
    for split_name, indices in evaluation_sets:
        actual = df.loc[indices, TARGET_COL].to_numpy(dtype=np.float64)
        ts = df.loc[indices, "timestamp"]
        lagged_price = df.loc[indices - 1, "rrp_AUD_per_MWh"].to_numpy(dtype=np.float64)
        for method in ["Persistence", "SeasonalPersistence"]:
            pred = calibrated_preds[method][split_name]
            values = metric_values(actual, pred, train_mean, train_range)
            metric_records.append({"method": method, "split": split_name, "seed": 0, **values})
            calibration_records.extend(regime_rows(method, split_name, actual, pred, ts,
                                                    lagged_price, train_price, None,
                                                    train_mean, train_range))
        for seed in args.seeds:
            pred = calibrated_preds[f"TCN_seed{seed}"][split_name]
            values = metric_values(actual, pred, train_mean, train_range)
            metric_records.append({"method": "TCN", "split": split_name, "seed": seed, **values})
            if seed == primary_seed:
                calibration_records.extend(regime_rows("TCN", split_name, actual, pred, ts,
                                                        lagged_price, train_price, uncertainty_thresholds,
                                                        train_mean, train_range))

        # Keep the main prediction artifact compact (full validation and test),
        # while retaining raw and calibrated intervals for auditability.
        if split_name in {"validation", "test"}:
            frame = pd.DataFrame({"timestamp": ts.to_numpy(), "split": split_name,
                                  "actual_wind_generation_MWh": actual})
            for method in ["Persistence", "SeasonalPersistence"]:
                prefix = method.lower()
                raw = baseline_raw[method][split_name]
                pred = calibrated_preds[method][split_name]
                for suffix, values in [("raw", raw), ("", pred)]:
                    name = f"{prefix}_{suffix}_" if suffix else f"{prefix}_"
                    frame[f"{name}q10"] = values[:, 0]
                    frame[f"{name}q50"] = values[:, 1]
                    frame[f"{name}q90"] = values[:, 2]
            for seed in args.seeds:
                prefix = f"tcn_seed{seed}"
                raw = tcn_raw[seed][split_name]
                pred = calibrated_preds[f"TCN_seed{seed}"][split_name]
                for suffix, values in [("raw", raw), ("", pred)]:
                    name = f"{prefix}_{suffix}_" if suffix else f"{prefix}_"
                    frame[f"{name}q10"] = values[:, 0]
                    frame[f"{name}q50"] = values[:, 1]
                    frame[f"{name}q90"] = values[:, 2]
                pd.DataFrame({"timestamp": ts.to_numpy(), "split": split_name,
                              "actual_wind_generation_MWh": actual,
                              "q10": pred[:, 0], "q50": pred[:, 1], "q90": pred[:, 2],
                              "q10_raw": raw[:, 0], "q50_raw": raw[:, 1], "q90_raw": raw[:, 2]}).to_csv(
                                  PREDICTION_DIR / f"tcn_seed{seed}_{split_name}.csv", index=False)
            combined.append(frame)

    forecast_frame = pd.concat(combined, ignore_index=True)
    forecast_frame.to_csv(PREDICTION_DIR / "baseline_forecasts.csv", index=False)
    metrics_frame = pd.DataFrame(metric_records)
    metrics_frame.to_csv(TABLE_DIR / "forecasting_metrics.csv", index=False)
    calibration_frame = pd.DataFrame(calibration_records)
    calibration_frame.to_csv(TABLE_DIR / "interval_calibration.csv", index=False)
    pd.DataFrame(run_records).to_csv(TABLE_DIR / "tcn_seed_stability.csv", index=False)
    with (REPRO_DIR / "gate2_cqr_calibration.json").open("w", encoding="utf-8") as handle:
        json.dump({"method": "split-CQR additive margin", "nominal_coverage": 0.8,
                   "calibration_fraction": args.calibration_fraction,
                   "calibration_start": str(df.loc[calibration_indices[0], "timestamp"]),
                   "calibration_end": str(df.loc[calibration_indices[-1], "timestamp"]),
                   "margins_MWh": calibration_margins,
                   "test_observations_used_for_calibration": False}, handle, indent=2)

    # Persist a machine-readable manifest so later gates can verify that no test tuning occurred.
    manifest = {
        "gate": "Gate 2",
        "data": str(args.data),
        "context_steps": args.context,
        "horizon_steps": 1,
        "features": FEATURE_COLS,
        "target": TARGET_COL,
        "split": {
            "train_end_exclusive": str(train_end),
            "validation_end_exclusive": str(val_end),
            "train_targets": int(len(train_indices)),
            "validation_targets": int(len(val_indices)),
            "validation_tune_targets": int(len(tune_indices)),
            "validation_calibration_targets": int(len(calibration_indices)),
            "test_targets": int(len(test_indices)),
        },
        "scaling": "standard scaler fit on rows before train_end_exclusive only",
        "baseline_residual_quantiles": "q0.1/q0.9 residuals fit on training targets only",
        "tcn_seeds": list(args.seeds),
        "primary_seed_for_calibration": int(primary_seed),
        "calibration": {
            "method": "split-CQR additive margin",
            "nominal_coverage": 0.8,
            "validation_tail_fraction": args.calibration_fraction,
            "test_observations_used": False,
            "margins_file": str(REPRO_DIR / "gate2_cqr_calibration.json"),
        },
        "device": str(device),
        "config_path": str(CONFIG_PATH),
    }
    with (REPRO_DIR / "gate2_run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print("Wrote:")
    for path in [PREDICTION_DIR / "baseline_forecasts.csv",
                 TABLE_DIR / "forecasting_metrics.csv",
                 TABLE_DIR / "interval_calibration.csv",
                 TABLE_DIR / "tcn_seed_stability.csv"]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
