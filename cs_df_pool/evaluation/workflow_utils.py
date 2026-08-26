"""Shared, leakage-safe utilities for the frozen evaluation workflows."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cs_df_pool.decision.df_pool import (economic_loss, metrics, nonconformity,
                                  pinball_loss, pool_quantiles, rolling_cqr)


DATA_PATH = ROOT / "data" / "processed" / "VIC_NEM_30min_2017-2021.csv"
PREDICTION_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"
LOSS_DIR = ROOT / "results" / "economic_losses"
REPRO_DIR = ROOT / "results" / "reproducibility"

TRAIN_END = pd.Timestamp("2020-04-18 16:30:00")
VAL_END = pd.Timestamp("2020-11-23 20:00:00")
SEEDS = [17, 23, 31]
REQUIRED_FINAL_SEEDS = [17, 23, 31]
RATIOS: List[Tuple[int, int]] = [(1, 1), (2, 1), (3, 1), (1, 2), (1, 3)]
PRIMARY_RATIO = (2, 1)
NOMINAL = 0.80
FIXED_WINDOW = 672
POOL_MODELS = ["Causal_TCN", "PatchTST_lite", "HGBQuantile", "LightGBMQuantile", "BiGRU", "LSTM"]
FILE_TAGS = {
    "Causal_TCN": "tcn", "PatchTST_lite": "PatchTST_lite",
    "HGBQuantile": "HGBQuantile", "LightGBMQuantile": "LightGBMQuantile",
    "BiGRU": "BiGRU", "LSTM": "LSTM",
}
RAW_QUANTILE_COLUMNS = ["q10_raw", "q50_raw", "q90_raw"]
PRIMARY = "CS_DFPool_unconstrained"
COST = "CostSensitive"
DFPOOL = "DFPool_CausalCQR"
ADAPTIVE = "AdaptiveCQR_TCN"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_market() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    data["wind_lagged_MWh"] = data["wind_generation_MWh"].shift(1)
    data["rrp_lagged_AUD_per_MWh"] = data["rrp_AUD_per_MWh"].shift(1)
    return data


def load_components(seed: int, split: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load raw candidate quantiles and enforce ordering before pooling.

    Neural candidates are already non-crossing by construction. Independently
    fitted tree quantiles can cross, so every candidate triplet is passed
    through the same deterministic cumulative-maximum non-crossing correction. The
    post-pooling rolling CQR stage is intentionally applied only afterwards.
    """
    frames = []
    for model in POOL_MODELS:
        path = PREDICTION_DIR / f"{FILE_TAGS[model]}_seed{seed}_{split}.csv"
        frame = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        frames.append(frame)
    ref = frames[0]
    for model, frame in zip(POOL_MODELS[1:], frames[1:]):
        if not ref["timestamp"].equals(frame["timestamp"]):
            raise AssertionError(f"Timestamp mismatch for {model} seed {seed} {split}")
    for model, frame in zip(POOL_MODELS, frames):
        missing = set(RAW_QUANTILE_COLUMNS).difference(frame.columns)
        if missing:
            raise KeyError(f"Raw quantiles missing for {model} seed {seed} {split}: {sorted(missing)}")
    components = np.stack(
        [frame[RAW_QUANTILE_COLUMNS].to_numpy(dtype=np.float64) for frame in frames],
        axis=1,
    )
    components = np.maximum.accumulate(components, axis=2)
    return ref, components


def shifted_interval(base: np.ndarray, delta: float) -> np.ndarray:
    out = np.asarray(base, dtype=np.float64).copy()
    out[:, 1] = np.maximum(out[:, 1] + delta, 0.0)
    out[:, 0] = np.minimum(out[:, 0], out[:, 1])
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])
    return out


def fit_weights(components: np.ndarray, actual: np.ndarray, price: np.ndarray,
                *, economic_coef: float = 1.0, pinball_coef: float = 0.20,
                trust_coef: float = 0.10, trust_radius: Optional[float] = 0.75) -> Dict[str, object]:
    """Fit a simplex pool for a predeclared objective ablation.

    The released workflow calls this function with ``trust_coef=0`` and
    ``trust_radius=None``. The optional arguments remain only for reading
    frozen development artifacts and do not define the current method.
    """
    n_models = components.shape[1]
    anchor = np.zeros(n_models, dtype=np.float64)
    anchor[0] = 1.0
    econ_scale = max(float(economic_loss(actual, components[:, 0, 1], price, 2, 1).mean()), 1e-9)
    pin_scale = max(float(pinball_loss(actual, components[:, 0]).mean()), 1e-9)

    def objective(weights: np.ndarray) -> float:
        pooled = pool_quantiles(components, weights)
        value = 0.0
        if economic_coef:
            value += economic_coef * float(economic_loss(actual, pooled[:, 1], price, 2, 1).mean()) / econ_scale
        if pinball_coef:
            value += pinball_coef * float(pinball_loss(actual, pooled).mean()) / pin_scale
        if trust_coef:
            value += trust_coef * float(np.sum((weights - anchor) ** 2))
        return float(value)

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if trust_radius is not None:
        constraints.append({"type": "ineq", "fun": lambda w: float(trust_radius - np.linalg.norm(w - anchor))})
    starts = [anchor, np.full(n_models, 1.0 / n_models)]
    if n_models >= 2:
        starts.append(np.array([0.8, 0.2] + [0.0] * (n_models - 2), dtype=np.float64))
    results = []
    for start in starts:
        result = minimize(objective, start, method="SLSQP", bounds=[(0.0, 1.0)] * n_models,
                          constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})
        if result.success and np.isfinite(result.fun):
            results.append(result)
    if not results:
        raise RuntimeError("Gate 5 simplex optimization failed")
    best = min(results, key=lambda r: float(r.fun))
    weights = np.asarray(best.x, dtype=np.float64)
    weights[np.abs(weights) < 1e-10] = 0.0
    weights /= weights.sum()
    return {
        "weights": weights, "objective": float(objective(weights)),
        "trust_distance": float(np.linalg.norm(weights - anchor)),
        "economic_coef": economic_coef, "pinball_coef": pinball_coef,
        "trust_coef": trust_coef, "trust_radius": trust_radius,
        "economic_scale": econ_scale, "pinball_scale": pin_scale,
    }


def make_variant(seed: int, name: str, components_val: np.ndarray, components_test: np.ndarray,
                 y_val: np.ndarray, price_val: np.ndarray, y_test: np.ndarray,
                 price_test: np.ndarray, tcn_q50_val: np.ndarray, *,
                 weights: Optional[np.ndarray] = None,
                 economic_coef: float = 1.0, pinball_coef: float = 0.20,
                 trust_coef: float = 0.10, trust_radius: Optional[float] = 0.75,
                 apply_cost_shift: bool = True) -> Dict[str, object]:
    tune_size = int(round(0.70 * len(y_val)))
    if weights is None:
        fit = fit_weights(components_val[:tune_size], y_val[:tune_size], price_val[:tune_size],
                          economic_coef=economic_coef, pinball_coef=pinball_coef,
                          trust_coef=trust_coef, trust_radius=trust_radius)
        weights = np.asarray(fit["weights"], dtype=np.float64)
    else:
        fit = {"weights": weights, "objective": np.nan, "trust_distance": float(np.linalg.norm(weights - np.eye(1, len(weights), 0).ravel()))}
    raw_val = pool_quantiles(components_val, weights)
    raw_test = pool_quantiles(components_test, weights)
    initial_scores = nonconformity(y_val[:tune_size], raw_val[:tune_size])
    val_calibrated, _ = rolling_cqr(raw_val[tune_size:], y_val[tune_size:], initial_scores, FIXED_WINDOW, NOMINAL)
    cal_scores = nonconformity(y_val[tune_size:], raw_val[tune_size:])
    test_calibrated, _ = rolling_cqr(raw_test, y_test, cal_scores, FIXED_WINDOW, NOMINAL)
    delta = float(np.quantile(y_val[:tune_size] - tcn_q50_val[:tune_size], 2 / 3))
    if apply_cost_shift:
        val_calibrated = shifted_interval(val_calibrated, delta)
        test_calibrated = shifted_interval(test_calibrated, delta)
    test_values = metrics(y_test, test_calibrated)
    test_loss = economic_loss(y_test, test_calibrated[:, 1], price_test, 2, 1)
    val_values = metrics(y_val[tune_size:], val_calibrated)
    return {
        "seed": seed, "variant": name, "weights": weights, "fit": fit,
        "delta_MWh": delta, "apply_cost_shift": apply_cost_shift,
        "val_metrics": val_values, "test_metrics": test_values,
        "test_loss": test_loss, "test_interval": test_calibrated,
        "val_interval": val_calibrated,
    }


def block_ci(values: np.ndarray, block_length: int = 7, repetitions: int = 5000,
             seed: int = 20260821) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    block_count = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(repetitions, block_count))
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = values[indices.reshape(repetitions, -1)[:, :n]]
    means = samples.mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def paired_stats(left: np.ndarray, right: np.ndarray, comparison: str,
                 ratio: str) -> Dict[str, object]:
    improvement = np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)
    statistic, p_value = wilcoxon(improvement, alternative="two-sided", zero_method="wilcox")
    ci_low, ci_high = block_ci(improvement)
    return {
        "comparison": comparison, "penalty_ratio": ratio,
        "n_paired_days": int(len(improvement)),
        "mean_improvement_AUD_equivalent": float(improvement.mean()),
        "median_improvement_AUD_equivalent": float(np.median(improvement)),
        "sd_improvement_AUD_equivalent": float(np.std(improvement, ddof=1)),
        "cohens_dz": float(improvement.mean() / max(np.std(improvement, ddof=1), 1e-12)),
        "win_rate_lower_proposed_loss": float(np.mean(improvement > 0)),
        "wilcoxon_p_value": float(p_value),
        "block_bootstrap_95ci_low": float(ci_low),
        "block_bootstrap_95ci_high": float(ci_high),
        "block_length_days": 7, "bootstrap_repetitions": 5000,
    }


def date_block_ci(values: np.ndarray, block_length: int = 7,
                  repetitions: int = 5000, seed: int = 20260822) -> Tuple[float, float]:
    """Circular seven-day bootstrap after seed aggregation."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    block_count = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(repetitions, block_count))
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = indices.reshape(repetitions, -1)[:, :n]
    return tuple(np.quantile(values[samples].mean(axis=1), [0.025, 0.975]))


def date_aggregated_stats(left: pd.DataFrame, right: pd.DataFrame,
                          comparison: str, ratio: str) -> Dict[str, object]:
    """Compare equal-weight seed means with calendar date as the unit."""
    left_daily = left.groupby("date")["daily_loss_AUD_equivalent"].mean()
    right_daily = right.groupby("date")["daily_loss_AUD_equivalent"].mean()
    common = pd.concat([left_daily.rename("left"), right_daily.rename("right")], axis=1).dropna()
    row = paired_stats(common["left"].to_numpy(), common["right"].to_numpy(), comparison, ratio)
    improvement = common["right"].to_numpy() - common["left"].to_numpy()
    row["block_bootstrap_95ci_low"], row["block_bootstrap_95ci_high"] = date_block_ci(improvement)
    row["n_calendar_days"] = row.pop("n_paired_days")
    row["n_seeds_averaged"] = len(SEEDS)
    return row


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted
