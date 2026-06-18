"""Shared datatypes across forecasting, portfolio, and backtest layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ForecastResult:
    """Single-asset forecast at one rebalance date."""

    ticker: str
    as_of: pd.Timestamp
    horizon: int
    point: float
    quantiles: dict[float, float]  # e.g. {0.1: ..., 0.9: ...}
    band_width: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForecastBatch:
    """Cross-section of forecasts for one rebalance."""

    as_of: pd.Timestamp
    horizon: int
    results: list[ForecastResult]

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {
                "ticker": r.ticker,
                "as_of": r.as_of,
                "horizon": r.horizon,
                "point": r.point,
                "band_width": r.band_width,
                **{f"q{int(q * 100)}": v for q, v in r.quantiles.items()},
            }
            for r in self.results
        ]
        return pd.DataFrame(rows)


@dataclass
class PortfolioWeights:
    """Target weights after optimization."""

    as_of: pd.Timestamp
    weights: dict[str, float]
    expected_returns: dict[str, float] = field(default_factory=dict)
    adjusted_returns: dict[str, float] = field(default_factory=dict)
    turnover: float | None = None


@dataclass
class BacktestConfig:
    """Resolved backtest parameters."""

    market: str
    horizons: list[int]
    primary_horizon: int
    context_length: int
    rebalance_frequency: str
    train_window_days: int
    step_days: int
    transaction_cost_bps: float


@dataclass
class StudyResult:
    """Output container for Study A/B/C."""

    study_id: str
    market: str
    forecast_metrics: dict[str, float]
    quantile_metrics: dict[str, float]
    portfolio_metrics: dict[str, float]
    run_at: datetime = field(default_factory=datetime.utcnow)
    artifacts_path: str | None = None
