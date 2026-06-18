"""Shared feature engineering pipeline."""

from __future__ import annotations

import pandas as pd


class FeaturePipeline:
    """
    Build model and portfolio features from OHLCV + covariates.

    Shared across markets:
    - log returns (target)
    - lagged returns 1/5/10/21d
    - RSI, volume z-score
    - market-relative strength (20d)
    - sector momentum 5d/20d
    - VIX / vol proxy
    """

    LAG_DAYS = (1, 5, 10, 21)
    RSI_WINDOW = 14
    REL_STRENGTH_WINDOW = 20

    def __init__(self, config: dict) -> None:
        self.config = config

    def log_returns(self, prices: pd.Series) -> pd.Series:
        import numpy as np

        return pd.Series(np.log(prices / prices.shift(1)), index=prices.index)

    def build_target(self, prices: pd.Series) -> pd.Series:
        import numpy as np

        return pd.Series(np.log(prices / prices.shift(1)), index=prices.index).dropna()

    def lagged_returns(self, returns: pd.Series) -> pd.DataFrame:
        out = {}
        for d in self.LAG_DAYS:
            out[f"ret_lag_{d}d"] = returns.shift(d)
        return pd.DataFrame(out, index=returns.index)

    def rsi(self, prices: pd.Series, window: int | None = None) -> pd.Series:
        w = window or self.RSI_WINDOW
        delta = prices.diff()
        gain = delta.clip(lower=0).rolling(w).mean()
        loss = (-delta.clip(upper=0)).rolling(w).mean()
        rs = gain / loss.replace(0, pd.NA)
        return 100 - (100 / (1 + rs))

    def volume_zscore(self, volume: pd.Series, window: int = 20) -> pd.Series:
        mu = volume.rolling(window).mean()
        sd = volume.rolling(window).std()
        return (volume - mu) / sd.replace(0, pd.NA)

    def market_relative_strength(
        self,
        stock_returns: pd.Series,
        benchmark_returns: pd.Series,
        window: int | None = None,
    ) -> pd.Series:
        w = window or self.REL_STRENGTH_WINDOW
        stock_cum = (1 + stock_returns).rolling(w).apply(lambda x: x.prod() - 1, raw=True)
        bench_cum = (1 + benchmark_returns).rolling(w).apply(lambda x: x.prod() - 1, raw=True)
        return stock_cum - bench_cum

    def build_features(
        self,
        ohlcv: pd.DataFrame,
        benchmark_returns: pd.Series,
        sector_returns: pd.DataFrame | None = None,
        vix: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Assemble full feature matrix for one ticker. Extend in market modules."""
        raise NotImplementedError("Compose per-ticker features; call india/us extensions")
