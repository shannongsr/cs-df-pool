#!/usr/bin/env python3
"""Screen additional quantile forecasting backbones under the locked Gate 2 protocol.

The script compares BiGRU, LSTM, and a compact PatchTST-style encoder against
the already completed CQR-TCN result. Each screening model uses the same
chronological validation-tune/calibration split and receives a validation-only
split-CQR margin before test evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from cs_df_pool.forecasting import train_gate2 as base


ROOT = base.ROOT
RESULTS = ROOT / "results"
PREDICTION_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"
REPRO_DIR = RESULTS / "reproducibility"
QUANTILES = base.QUANTILES


def monotonic_quantiles(raw: torch.Tensor) -> torch.Tensor:
    q10 = raw[..., 0:1]
    q50 = q10 + torch.nn.functional.softplus(raw[..., 1:2])
    q90 = q50 + torch.nn.functional.softplus(raw[..., 2:3])
    return torch.cat([q10, q50, q90], dim=-1)


class QuantileRNN(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, layers: int,
                 bidirectional: bool, dropout: float, pool_factor: int = 4):
        super().__init__()
        self.pool_factor = pool_factor
        recurrent_dropout = dropout if layers > 1 else 0.0
        recurrent_cls = nn.GRU if bidirectional else nn.LSTM
        self.recurrent = recurrent_cls(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=bidirectional,
        )
        output_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Linear(output_dim, 3)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool_factor > 1:
            length = (x.shape[1] // self.pool_factor) * self.pool_factor
            x = x[:, :length, :].reshape(x.shape[0], length // self.pool_factor,
                                         self.pool_factor, x.shape[2]).mean(dim=2)
        output, _ = self.recurrent(x)
        return monotonic_quantiles(self.head(output[:, -1, :]))


class QuantilePatchTST(nn.Module):
    def __init__(self, input_dim: int, context: int, d_model: int, heads: int,
                 layers: int, feedforward_dim: int, patch_length: int,
                 stride: int, dropout: float):
        super().__init__()
        self.patch_length = patch_length
        self.stride = stride
        n_patches = (context - patch_length) // stride + 1
        self.patch_projection = nn.Linear(patch_length * input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, n_patches, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = nn.Linear(d_model, 3)
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, context, features], with no values beyond the forecast origin.
        patches = x.unfold(dimension=1, size=self.patch_length, step=self.stride)
        patches = patches.permute(0, 1, 3, 2).contiguous()
        patches = patches.reshape(patches.shape[0], patches.shape[1], -1)
        tokens = self.patch_projection(patches) + self.position[:, :patches.shape[1], :]
        encoded = self.encoder(tokens)
        return monotonic_quantiles(self.head(encoded[:, -1, :]))


class QuantileDLinear(nn.Module):
    """Compact DLinear-style decomposition for one-step quantile forecasting."""

    def __init__(self, input_dim: int, context: int, moving_average: int = 25):
        super().__init__()
        self.input_dim = input_dim
        self.context = context
        self.moving_average = moving_average
        self.seasonal_linear = nn.Linear(context, 1)
        self.trend_linear = nn.Linear(context, 1)
        self.head = nn.Linear(input_dim, 3)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Decompose each feature independently, then mix the one-step feature
        # forecasts through a small quantile head.
        y = x.transpose(1, 2)  # [batch, features, context]
        kernel = self.moving_average
        pad_left = kernel // 2
        pad_right = kernel - 1 - pad_left
        padded = torch.nn.functional.pad(y, (pad_left, pad_right), mode="replicate")
        trend = torch.nn.functional.avg_pool1d(padded, kernel_size=kernel, stride=1)
        seasonal = y - trend
        seasonal_one = self.seasonal_linear(seasonal).squeeze(-1)
        trend_one = self.trend_linear(trend).squeeze(-1)
        return monotonic_quantiles(self.head(seasonal_one + trend_one))


def make_model(name: str, context: int) -> nn.Module:
    if name == "BiGRU":
        return QuantileRNN(input_dim=len(base.FEATURE_COLS), hidden_size=64,
                           layers=2, bidirectional=True, dropout=0.1, pool_factor=4)
    if name == "LSTM":
        return QuantileRNN(input_dim=len(base.FEATURE_COLS), hidden_size=64,
                           layers=2, bidirectional=False, dropout=0.1, pool_factor=4)
    if name == "PatchTST_lite":
        return QuantilePatchTST(input_dim=len(base.FEATURE_COLS), context=context,
                               d_model=64, heads=4, layers=2, feedforward_dim=128,
                               patch_length=16, stride=8, dropout=0.1)
    if name == "DLinear":
        return QuantileDLinear(input_dim=len(base.FEATURE_COLS), context=context,
                               moving_average=25)
    raise ValueError(f"Unknown model: {name}")


def train_model(model_name: str, train_ds: base.Dataset, tune_ds: base.Dataset,
                args: argparse.Namespace, seed: int, device: torch.device) -> Tuple[nn.Module, Dict[str, object]]:
    base.set_seed(seed)
    model = make_model(model_name, args.context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-5
    )
    train_loader = base.make_loader(train_ds, args.batch_size, True, seed)
    tune_loader = base.make_loader(tune_ds, args.batch_size, False, seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x.to(device))
            loss = base.pinball_loss(pred, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in tune_loader:
                val_losses.append(float(base.pinball_loss(model(x.to(device)), y.to(device)).cpu()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_pinball_scaled": train_loss,
                        "val_pinball_scaled": val_loss,
                        "learning_rate": float(optimizer.param_groups[0]["lr"])})
        if epoch == 1 or epoch % 5 == 0:
            print(f"  {model_name} seed={seed} epoch={epoch:03d} train={train_loss:.6f} "
                  f"val={val_loss:.6f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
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
    checkpoint = REPRO_DIR / f"gate2_screen_{model_name}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "seed": seed,
                "best_epoch": best_epoch, "best_val_pinball_scaled": best_val,
                "model": model_name, "config": vars(args)}, checkpoint)
    with (REPRO_DIR / f"gate2_screen_{model_name}_seed{seed}_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return model, {"model": model_name, "seed": seed, "best_epoch": best_epoch,
                   "best_val_pinball_scaled": best_val, "epochs_run": len(history),
                   "checkpoint": str(checkpoint)}


def choose_device(name: str) -> torch.device:
    if name == "mps" or (name == "auto" and torch.backends.mps.is_available()):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if name == "mps":
            raise RuntimeError("MPS requested but unavailable")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DATA_PATH)
    parser.add_argument("--context", type=int, default=336)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--calibration-fraction", type=float, default=0.30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--models", nargs="+", default=["BiGRU", "LSTM", "PatchTST_lite"])
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for directory in [PREDICTION_DIR, TABLE_DIR, REPRO_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = choose_device(args.device)
    print(f"Comparison device: {device}")

    df = base.load_data(args.data)
    timestamp_values = df["timestamp"].to_numpy()
    train_end = pd.Timestamp("2020-04-18 16:30:00")
    val_end = pd.Timestamp("2020-11-23 20:00:00")
    usable = np.arange(args.context, len(df), dtype=np.int64)
    train_idx = usable[timestamp_values[usable] < train_end]
    val_idx = usable[(timestamp_values[usable] >= train_end) & (timestamp_values[usable] < val_end)]
    test_idx = usable[timestamp_values[usable] >= val_end]
    cal_size = max(1, int(round(len(val_idx) * args.calibration_fraction)))
    tune_idx = val_idx[:-cal_size]
    cal_idx = val_idx[-cal_size:]
    train_mask = timestamp_values < train_end
    stats = base.standard_stats(df, train_mask)
    features, target = base.scale_arrays(df, stats)
    windows = np.ascontiguousarray(np.moveaxis(
        np.lib.stride_tricks.sliding_window_view(features, args.context, axis=0), 1, 2
    ))
    train_ds = base.WindowDataset(windows, target, train_idx, args.context)
    tune_ds = base.WindowDataset(windows, target, tune_idx, args.context)
    val_ds = base.WindowDataset(windows, target, val_idx, args.context)
    cal_ds = base.WindowDataset(windows, target, cal_idx, args.context)
    test_ds = base.WindowDataset(windows, target, test_idx, args.context)

    actual_cal = df.loc[cal_idx, base.TARGET_COL].to_numpy(dtype=np.float64)
    train_mean = stats["target"]["mean"]
    train_range = stats["target"]["train_range"]
    metrics: List[Dict[str, object]] = []
    manifests: List[Dict[str, object]] = []
    for model_name in args.models:
        for seed in args.seeds:
            model, record = train_model(model_name, train_ds, tune_ds, args, seed, device)
            manifests.append(record)
            raw = {
                "validation": base.predict_model(model, base.make_loader(val_ds, args.batch_size, False, seed),
                                                  device, stats["target"]["mean"], stats["target"]["std"]),
                "validation_calibration": base.predict_model(model, base.make_loader(cal_ds, args.batch_size, False, seed),
                                                               device, stats["target"]["mean"], stats["target"]["std"]),
                "test": base.predict_model(model, base.make_loader(test_ds, args.batch_size, False, seed),
                                             device, stats["target"]["mean"], stats["target"]["std"]),
            }
            margin = base.fit_cqr_margin(actual_cal, raw["validation_calibration"])
            calibrated = {split: base.apply_cqr_margin(pred, margin) for split, pred in raw.items()}
            for split, idx in [("validation", val_idx), ("validation_calibration", cal_idx), ("test", test_idx)]:
                actual = df.loc[idx, base.TARGET_COL].to_numpy(dtype=np.float64)
                values = base.metric_values(actual, calibrated[split], train_mean, train_range)
                metrics.append({"model": model_name, "split": split, "seed": seed,
                                "cqr_margin_MWh": margin, **values})
            for split, idx in [("validation", val_idx), ("test", test_idx)]:
                actual = df.loc[idx, base.TARGET_COL].to_numpy(dtype=np.float64)
                frame = pd.DataFrame({"timestamp": df.loc[idx, "timestamp"].to_numpy(),
                                      "split": split, "actual_wind_generation_MWh": actual,
                                      "q10": calibrated[split][:, 0], "q50": calibrated[split][:, 1],
                                      "q90": calibrated[split][:, 2],
                                      "q10_raw": raw[split][:, 0], "q50_raw": raw[split][:, 1],
                                      "q90_raw": raw[split][:, 2]})
                frame.to_csv(PREDICTION_DIR / f"{model_name}_seed{seed}_{split}.csv", index=False)
    comparison = pd.DataFrame(metrics)
    # Add all already completed CQR-TCN seeds for a same-budget comparison.
    existing = pd.read_csv(TABLE_DIR / "forecasting_metrics.csv")
    tcn = existing[existing["method"] == "TCN"].copy()
    tcn = tcn.rename(columns={"method": "model"})
    tcn["model"] = "TCN_CQR"
    tcn["cqr_margin_MWh"] = np.nan
    metric_columns = list(base.metric_values(np.array([0.0]), np.zeros((1, 3)), 1.0, 1.0).keys())
    tcn_columns = ["model", "split", "seed", "cqr_margin_MWh", *metric_columns]
    comparison = pd.concat([tcn[tcn_columns], comparison], ignore_index=True)
    previous_path = TABLE_DIR / "model_comparison_metrics.csv"
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        replaced_models = {"TCN_CQR", *args.models}
        previous = previous[
            ~(
                previous["model"].isin(replaced_models)
                & previous["seed"].isin(args.seeds)
            )
        ]
        comparison = pd.concat([previous, comparison], ignore_index=True)
    comparison.to_csv(TABLE_DIR / "model_comparison_metrics.csv", index=False)
    summary = comparison[comparison["split"].isin(["validation_calibration", "test"])].copy()
    summary.to_csv(TABLE_DIR / "model_comparison_summary.csv", index=False)
    manifest = {
        "protocol": "Gate 2 CQR screening",
        "models": args.models,
        "seeds": args.seeds,
        "device": str(device),
        "context_steps": args.context,
        "validation_tune_targets": int(len(tune_idx)),
        "validation_calibration_targets": int(len(cal_idx)),
        "test_targets": int(len(test_idx)),
        "calibration_method": "split-CQR additive margin fit on validation_calibration only",
        "test_tuning": False,
        "runs": manifests,
    }
    with (REPRO_DIR / "gate2_model_comparison_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote {TABLE_DIR / 'model_comparison_metrics.csv'}")


if __name__ == "__main__":
    main()
