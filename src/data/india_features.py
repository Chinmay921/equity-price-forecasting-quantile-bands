"""India-specific features: Nifty-relative strength, high-beta sector flag."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.features import FeaturePipeline
from src.utils.config import PROJECT_ROOT


class IndiaFeaturePipeline(FeaturePipeline):
    def nifty_relative_strength(
        self,
        stock_returns: pd.Series,
        nifty_returns: pd.Series,
        window: int = 20,
    ) -> pd.Series:
        return self.market_relative_strength(stock_returns, nifty_returns, window)

    def high_beta_sector_flag(self, ticker: str) -> int:
        mapping_path = PROJECT_ROOT / "data/raw/india/metadata/sector_mapping.json"
        if not mapping_path.exists():
            return 0
        with mapping_path.open() as f:
            mapping = json.load(f)
        high_beta = set(mapping.get("high_beta_sectors", []))
        sector = mapping.get("ticker_to_sector", {}).get(ticker, "")
        return int(sector in high_beta)

    def build_features(
        self,
        ohlcv: pd.DataFrame,
        benchmark_returns: pd.Series,
        sector_returns: pd.DataFrame | None = None,
        vix: pd.Series | None = None,
        *,
        ticker: str = "",
        nifty_returns: pd.Series | None = None,
    ) -> pd.DataFrame:
        close = ohlcv["Close"] if "Close" in ohlcv.columns else ohlcv.iloc[:, 0]
        volume = ohlcv["Volume"] if "Volume" in ohlcv.columns else pd.Series(0, index=ohlcv.index)
        ret = self.build_target(close)
        feats = self.lagged_returns(ret)
        feats["rsi"] = self.rsi(close)
        feats["volume_z"] = self.volume_zscore(volume)
        feats["mkt_rel_20d"] = self.market_relative_strength(ret, benchmark_returns)
        if nifty_returns is not None:
            feats["nifty_rel_20d"] = self.nifty_relative_strength(ret, nifty_returns)
        feats["high_beta_sector"] = self.high_beta_sector_flag(ticker)
        if vix is not None:
            feats["vix"] = vix.reindex(feats.index).ffill()
        if sector_returns is not None:
            # Add 5-day and 20-day momentum for each India sector basket
            for col in sector_returns.columns:
                aligned = sector_returns[col].reindex(feats.index).ffill()
                feats[f"{col}_mom_5d"] = aligned.rolling(5).sum()
                feats[f"{col}_mom_20d"] = aligned.rolling(20).sum()
        return feats.dropna(how="all")
