"""Plotting utilities for forecasts and portfolio curves (stubs)."""

from __future__ import annotations

import pandas as pd


def plot_quantile_fan(
    history: pd.Series,
    point_forecast: pd.Series,
    quantile_bands: pd.DataFrame,
    *,
    title: str = "",
) -> None:
    """Plot historical series with quantile fan. Implement with matplotlib/plotly."""
    raise NotImplementedError("Implement in visualization pass")


def plot_equity_curve(returns: pd.Series, benchmark: pd.Series | None = None) -> None:
    """Plot cumulative returns vs benchmark."""
    raise NotImplementedError("Implement in visualization pass")
