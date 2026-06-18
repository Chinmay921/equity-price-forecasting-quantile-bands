"""US market adapter."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.market_adapters.base_adapter import BaseMarketAdapter
from src.utils.config import PROJECT_ROOT


class USMarketAdapter(BaseMarketAdapter):
    """S&P 100 / sector ETF universe, SPY benchmark."""

    def get_universe(self, as_of: pd.Timestamp | None = None) -> list[str]:
        tickers = self.config.get("universe", {}).get("tickers", [])
        if tickers:
            return tickers
        meta = PROJECT_ROOT / "data/raw/us/metadata/sp100_constituents.json"
        if meta.exists():
            with meta.open() as f:
                data = json.load(f)
            return data.get("tickers", [])
        return []

    def get_benchmark_ticker(self) -> str:
        return self.config.get("benchmark", {}).get("ticker", "SPY")

    def get_covariate_tickers(self) -> dict[str, str]:
        cov = self.config.get("covariates", {})
        out = {
            "vix": cov.get("vix", "^VIX"),
            "market_index": cov.get("market_index", "^GSPC"),
        }
        for etf in cov.get("sector_etfs", []):
            out[f"sector_{etf}"] = etf
        return out

    def apply_liquidity_filter(self, prices: pd.DataFrame) -> list[str]:
        min_vol = self.config.get("universe", {}).get("min_avg_volume_usd", 5_000_000)
        # Full ADV filter implemented in data pass; pass-through for scaffold
        _ = min_vol
        return [c for c in prices.columns if prices[c].notna().sum() > 200]
