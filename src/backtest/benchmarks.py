"""Baseline strategies for comparison."""

from __future__ import annotations

import pandas as pd


class BenchmarkStrategy:
    name: str = "benchmark"

    def weights(self, as_of: pd.Timestamp, universe: list[str], data: pd.DataFrame) -> dict[str, float]:
        raise NotImplementedError


class EqualWeightBenchmark(BenchmarkStrategy):
    name = "equal_weight"

    def weights(self, as_of: pd.Timestamp, universe: list[str], data: pd.DataFrame) -> dict[str, float]:
        n = len(universe)
        if n == 0:
            return {}
        w = 1.0 / n
        return {t: w for t in universe}


class BuyAndHoldBenchmark(BenchmarkStrategy):
    """100% benchmark ETF/index proxy."""

    name = "buy_and_hold_benchmark"

    def __init__(self, benchmark_ticker: str) -> None:
        self.benchmark_ticker = benchmark_ticker

    def weights(self, as_of: pd.Timestamp, universe: list[str], data: pd.DataFrame) -> dict[str, float]:
        return {self.benchmark_ticker: 1.0}


class MomentumTopN(BenchmarkStrategy):
    name = "momentum_top_n"

    def __init__(self, n: int = 10, lookback: int = 20) -> None:
        self.n = n
        self.lookback = lookback

    def weights(self, as_of: pd.Timestamp, universe: list[str], data: pd.DataFrame) -> dict[str, float]:
        """Equal-weight the top-N tickers by trailing cumulative return up to as_of."""
        if data.empty or not universe:
            return {}
        window = data.loc[:as_of].tail(self.lookback)
        trailing = window.sum()
        trailing = trailing.reindex(universe).dropna()
        top = trailing.nlargest(min(self.n, len(trailing))).index.tolist()
        if not top:
            return {}
        w = 1.0 / len(top)
        return {t: w for t in top}
