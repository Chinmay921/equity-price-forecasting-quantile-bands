"""Forecast, quantile, and portfolio metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.quantile_utils import empirical_coverage


def forecast_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def forecast_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def sign_hit_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def quantile_metrics(
    realized: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    return {
        "coverage": empirical_coverage(realized, lower, upper),
        "avg_band_width": float(np.mean(upper - lower)),
    }


def metrics_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
