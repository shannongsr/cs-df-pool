"""Leakage-safe primitives for decision-focused probabilistic pooling.

The pool uses a common simplex weight vector for q10/q50/q90, which preserves
quantile ordering whenever the component intervals are ordered. The economic
objective is used only on an offline validation partition. Test-time interval
calibration is causal: the realised target is admitted only after the current
forecast has been issued.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


def nonconformity(actual: np.ndarray, raw_pred: np.ndarray) -> np.ndarray:
    """CQR interval score with zero penalty for points already covered."""
    actual = np.asarray(actual, dtype=np.float64)
    raw_pred = np.asarray(raw_pred, dtype=np.float64)
    return np.maximum.reduce([
        raw_pred[:, 0] - actual,
        actual - raw_pred[:, 2],
        np.zeros(len(actual), dtype=np.float64),
    ])


def pool_quantiles(component_predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool ``(n, models, 3)`` quantiles with a common simplex weight vector."""
    component_predictions = np.asarray(component_predictions, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if component_predictions.ndim != 3 or component_predictions.shape[-1] != 3:
        raise ValueError("component_predictions must have shape (n, models, 3)")
    if len(weights) != component_predictions.shape[1]:
        raise ValueError("Weight dimension does not match the model pool")
    pooled = np.einsum("m,nmk->nk", weights, component_predictions)
    # Convex pooling should already be coherent; this protects against tiny
    # floating-point violations and malformed external files.
    pooled[:, 1] = np.maximum(pooled[:, 1], pooled[:, 0])
    pooled[:, 2] = np.maximum(pooled[:, 2], pooled[:, 1])
    pooled[:, 0] = np.minimum(pooled[:, 0], pooled[:, 1])
    return pooled


def pinball_loss(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Mean three-quantile pinball loss per observation."""
    actual = np.asarray(actual, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    taus = np.asarray([0.1, 0.5, 0.9], dtype=np.float64)
    error = actual[:, None] - pred
    return np.maximum(taus * error, (taus - 1.0) * error).mean(axis=1)


def economic_loss(actual: np.ndarray, forecast: np.ndarray, price: np.ndarray,
                  under_penalty: float = 2.0, over_penalty: float = 1.0) -> np.ndarray:
    """Ex-post asymmetric exposure loss used by the Gate 3 evaluator."""
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    price = np.asarray(price, dtype=np.float64)
    weight = np.maximum(np.abs(price), 1.0)
    return weight * (
        under_penalty * np.maximum(actual - forecast, 0.0)
        + over_penalty * np.maximum(forecast - actual, 0.0)
    )


def rolling_cqr(raw_pred: np.ndarray, actual: np.ndarray, initial_scores: np.ndarray,
                window: int, nominal: float = 0.80) -> Tuple[np.ndarray, np.ndarray]:
    """Causal rolling CQR; current ``actual[i]`` is appended after prediction."""
    raw_pred = np.asarray(raw_pred, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    scores = list(np.asarray(initial_scores[-window:], dtype=np.float64))
    calibrated = np.empty_like(raw_pred, dtype=np.float64)
    margins = np.empty(len(raw_pred), dtype=np.float64)
    for i in range(len(raw_pred)):
        ordered = np.sort(np.asarray(scores, dtype=np.float64))
        rank = min(max(int(np.ceil((len(ordered) + 1) * nominal)), 1), len(ordered))
        margin = float(ordered[rank - 1])
        margins[i] = margin
        calibrated[i, 0] = raw_pred[i, 0] - margin
        calibrated[i, 1] = raw_pred[i, 1]
        calibrated[i, 2] = max(raw_pred[i, 2] + margin, calibrated[i, 1])
        scores.append(float(nonconformity(actual[i:i + 1], raw_pred[i:i + 1])[0]))
        if len(scores) > window:
            scores.pop(0)
    return calibrated, margins


def choose_window(raw_cal: np.ndarray, actual_cal: np.ndarray,
                  initial_scores: np.ndarray, windows: Iterable[int],
                  nominal: float = 0.80) -> Tuple[int, Dict[str, Dict[str, float]]]:
    """Select the window using validation calibration only."""
    results: Dict[str, Dict[str, float]] = {}
    for window in windows:
        pred, _ = rolling_cqr(raw_cal, actual_cal, initial_scores, int(window), nominal)
        coverage = float(np.mean((actual_cal >= pred[:, 0]) & (actual_cal <= pred[:, 2])))
        width = float(np.mean(np.maximum(pred[:, 2] - pred[:, 0], 0.0)))
        results[str(int(window))] = {
            "PICP": coverage,
            "PINAW_MWh": width,
            "pinball_loss_MWh": float(pinball_loss(actual_cal, pred).mean()),
        }
    selected = min((int(w) for w in windows), key=lambda w: (
        abs(results[str(w)]["PICP"] - nominal), results[str(w)]["PINAW_MWh"]
    ))
    return selected, results


def metrics(actual: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Return reviewer-facing point, probabilistic, and coverage metrics."""
    actual = np.asarray(actual, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    error = pred[:, 1] - actual
    covered = (actual >= pred[:, 0]) & (actual <= pred[:, 2])
    return {
        "MAE_MWh": float(np.mean(np.abs(error))),
        "RMSE_MWh": float(np.sqrt(np.mean(error ** 2))),
        "pinball_loss_MWh": float(pinball_loss(actual, pred).mean()),
        "PICP": float(np.mean(covered)),
        "PINAW_MWh": float(np.mean(np.maximum(pred[:, 2] - pred[:, 0], 0.0))),
        "n_samples": int(len(actual)),
    }
