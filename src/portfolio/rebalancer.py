"""Weekly rebalance with transaction costs."""

from __future__ import annotations

import pandas as pd

from src.types import PortfolioWeights


class Rebalancer:
    def __init__(self, config: dict) -> None:
        self.cost_bps = config.get("backtest", {}).get("transaction_cost_bps", 10)
        if "portfolio_overrides" in config:
            self.cost_bps = config["portfolio_overrides"].get(
                "transaction_cost_bps", self.cost_bps
            )

    def turnover(self, old: dict[str, float], new: dict[str, float]) -> float:
        tickers = set(old) | set(new)
        return 0.5 * sum(abs(new.get(t, 0) - old.get(t, 0)) for t in tickers)

    def apply_costs(self, turnover: float, portfolio_value: float) -> float:
        return portfolio_value * turnover * (self.cost_bps / 10_000)

    def rebalance_dates(self, index: pd.DatetimeIndex, frequency: str = "W-FRI") -> pd.DatetimeIndex:
        return pd.DatetimeIndex(index.to_series().resample(frequency).last().dropna().index)
