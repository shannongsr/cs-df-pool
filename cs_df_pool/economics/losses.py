"""Leakage-safe economic loss functions for Gate 3."""

from __future__ import annotations

import numpy as np


PRICE_SCHEMES = {
    "abs_floor_1": "max(abs(RRP), 1.0)",
    "positive_floor_0": "max(RRP, 0.0)",
    "abs_floor_5": "max(abs(RRP), 5.0)",
}


def price_weight(price: np.ndarray, scheme: str = "abs_floor_1") -> np.ndarray:
    """Return a non-negative ex-post price exposure coefficient."""
    price = np.asarray(price, dtype=np.float64)
    if scheme == "abs_floor_1":
        weight = np.maximum(np.abs(price), 1.0)
    elif scheme == "positive_floor_0":
        weight = np.maximum(price, 0.0)
    elif scheme == "abs_floor_5":
        weight = np.maximum(np.abs(price), 5.0)
    else:
        raise ValueError(f"Unknown price-weight scheme: {scheme}")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Price weights must be finite and non-negative")
    return weight


def asymmetric_exposure_loss(
    actual: np.ndarray,
    forecast: np.ndarray,
    future_price: np.ndarray,
    under_penalty: float,
    over_penalty: float,
    scheme: str = "abs_floor_1",
) -> dict[str, np.ndarray]:
    """Compute interval-level asymmetric exposure loss.

    ``future_price`` is deliberately accepted only by this ex-post evaluator;
    the decision-baseline code never receives it.
    """
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    if actual.shape != forecast.shape:
        raise ValueError("Actual and forecast arrays must have the same shape")
    if under_penalty <= 0 or over_penalty <= 0:
        raise ValueError("Penalty ratios must be positive")
    weight = price_weight(future_price, scheme)
    under_error = np.maximum(actual - forecast, 0.0)
    over_error = np.maximum(forecast - actual, 0.0)
    under_component = weight * under_penalty * under_error
    over_component = weight * over_penalty * over_error
    loss = under_component + over_component
    if not np.isfinite(loss).all() or (loss < -1e-10).any():
        raise AssertionError("Economic losses must be finite and non-negative")
    return {
        "price_weight": weight,
        "under_error_MWh": under_error,
        "over_error_MWh": over_error,
        "under_component_AUD_equivalent": under_component,
        "over_component_AUD_equivalent": over_component,
        "loss_AUD_equivalent": loss,
    }
