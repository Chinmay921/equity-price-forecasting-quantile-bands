"""US-specific features: VIX lags, sector ETF momentum."""

from __future__ import annotations

import pandas as pd

from src.data.features import FeaturePipeline


class USFeaturePipeline(FeaturePipeline):
    def vix_lags(self, vix: pd.Series, lags: list[int] | None = None) -> pd.DataFrame:
        lags = lags or self.config.get("features", {}).get("vix_lag_days", [1, 5, 10])
        return pd.DataFrame({f"vix_lag_{d}d": vix.shift(d) for d in lags}, index=vix.index)

    def sector_etf_momentum(self, sector_returns: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in sector_returns.columns:
            out[f"{col}_mom_5d"] = sector_returns[col].rolling(5).sum()
            out[f"{col}_mom_20d"] = sector_returns[col].rolling(20).sum()
        return pd.DataFrame(out, index=sector_returns.index)

    def build_features(
        self,
        ohlcv: pd.DataFrame,
        benchmark_returns: pd.Series,
        sector_returns: pd.DataFrame | None = None,
        vix: pd.Series | None = None,
    ) -> pd.DataFrame:
        close = ohlcv["Close"] if "Close" in ohlcv.columns else ohlcv.iloc[:, 0]
        volume = ohlcv["Volume"] if "Volume" in ohlcv.columns else pd.Series(0, index=ohlcv.index)
        ret = self.build_target(close)
        feats = self.lagged_returns(ret)
        feats["rsi"] = self.rsi(close)
        feats["volume_z"] = self.volume_zscore(volume)
        feats["mkt_rel_20d"] = self.market_relative_strength(ret, benchmark_returns)
        if vix is not None:
            feats = feats.join(self.vix_lags(vix))
        if sector_returns is not None:
            feats = feats.join(self.sector_etf_momentum(sector_returns))
        return feats.dropna(how="all")
