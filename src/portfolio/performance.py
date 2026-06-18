"""Portfolio performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    cum = (1 + returns).prod()
    n = len(returns)
    if n == 0:
        return 0.0
    return float(cum ** (periods_per_year / n) - 1)


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, *, periods_per_year: int = 252) -> float:
    excess = returns - rf / periods_per_year
    if excess.std() == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std())


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    dd = (wealth - peak) / peak
    return float(dd.min())


def information_ratio(strategy: pd.Series, benchmark: pd.Series) -> float:
    active = strategy - benchmark
    if active.std() == 0:
        return 0.0
    return float(np.sqrt(252) * active.mean() / active.std())


def summarize(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    out = {
        "ann_return": annualized_return(returns, periods_per_year),
        "ann_vol": float(returns.std() * np.sqrt(periods_per_year)),
        "sharpe": sharpe_ratio(returns, periods_per_year=periods_per_year),
        "max_drawdown": max_drawdown(returns),
    }
    if benchmark is not None:
        out["information_ratio"] = information_ratio(returns, benchmark)
    return out
