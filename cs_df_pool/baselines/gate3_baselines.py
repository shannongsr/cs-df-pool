"""Non-fuzzy, information-available economic decision baselines."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def fit_validation_parameters(
    train: pd.DataFrame,
    validation_actual: np.ndarray,
    validation_q50: np.ndarray,
    main_delta_fraction: float = 0.05,
) -> Dict[str, float]:
    """Fit only decision-time-safe parameters from training/validation data."""
    residual = validation_actual - validation_q50
    train_wind = np.maximum(train["wind_generation_MWh"].to_numpy(dtype=np.float64), 0.0)
    train_price = train["rrp_AUD_per_MWh"].to_numpy(dtype=np.float64)
    p33, p67 = np.quantile(train_price, [1 / 3, 2 / 3])
    return {
        "fixed_bias_MWh": float(np.mean(residual)),
        "train_wind_q99_MWh": float(np.quantile(train_wind, 0.99)),
        "price_q33_AUD_per_MWh": float(p33),
        "price_q67_AUD_per_MWh": float(p67),
        "price_threshold_delta_MWh": float(main_delta_fraction * np.quantile(train_wind, 0.99)),
    }


def interpolate_economic_quantile(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray,
                                  tau: float) -> np.ndarray:
    """Interpolate the available Q0.1/Q0.5/Q0.9 forecast for a cost quantile."""
    if not 0.1 <= tau <= 0.9:
        raise ValueError("Economic quantile must be within [0.1, 0.9]")
    if tau <= 0.5:
        fraction = (tau - 0.1) / 0.4
        return q10 + fraction * (q50 - q10)
    fraction = (tau - 0.5) / 0.4
    return q50 + fraction * (q90 - q50)


def build_decision_forecasts(
    test: pd.DataFrame,
    validation_actual: np.ndarray,
    validation_q50: np.ndarray,
    train: pd.DataFrame,
    under_penalty: float,
    over_penalty: float,
    main_delta_fraction: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Build all Gate 3 forecasts without accessing future test price."""
    params = fit_validation_parameters(train, validation_actual, validation_q50,
                                        main_delta_fraction=main_delta_fraction)
    q10 = test["q10"].to_numpy(dtype=np.float64)
    q50 = test["q50"].to_numpy(dtype=np.float64)
    q90 = test["q90"].to_numpy(dtype=np.float64)
    lagged_price = test["rrp_lagged_AUD_per_MWh"].to_numpy(dtype=np.float64)
    actual_lagged = test["wind_lagged_MWh"].to_numpy(dtype=np.float64)
    tau = under_penalty / (under_penalty + over_penalty)
    threshold_delta = params["price_threshold_delta_MWh"]
    price_adjustment = np.where(
        lagged_price >= params["price_q67_AUD_per_MWh"], threshold_delta,
        np.where(lagged_price <= params["price_q33_AUD_per_MWh"], -threshold_delta, 0.0),
    )
    forecasts = {
        "AdaptiveCQR_TCN": q50,
        "Persistence": np.maximum(actual_lagged, 0.0),
        "FixedBias": np.maximum(q50 + params["fixed_bias_MWh"], 0.0),
        "PriceThreshold": np.maximum(q50 + price_adjustment, 0.0),
        "CostSensitive": np.maximum(
            q50 + np.quantile(validation_actual - validation_q50, tau), 0.0
        ),
        "InterpolatedDecisionQuantile": np.maximum(interpolate_economic_quantile(q10, q50, q90, tau), 0.0),
    }
    if any(not np.isfinite(values).all() for values in forecasts.values()):
        raise ValueError("Decision baseline produced non-finite forecasts")
    return forecasts
