"""India (NSE) market adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.market_adapters.base_adapter import BaseMarketAdapter
from src.utils.config import PROJECT_ROOT


class IndiaMarketAdapter(BaseMarketAdapter):
    """Nifty universe, ^NSEI benchmark, NSE .NS tickers."""

    def ticker_suffix(self) -> str:
        return ".NS"

    def get_universe(self, as_of: pd.Timestamp | None = None) -> list[str]:
        tickers = self.config.get("universe", {}).get("tickers", [])
        if tickers:
            return self._ensure_suffix(tickers)
        meta = PROJECT_ROOT / "data/raw/india/metadata/nifty50_constituents.json"
        if meta.exists():
            with meta.open() as f:
                data = json.load(f)
            return self._ensure_suffix(data.get("tickers", []))
        return []

    def get_benchmark_ticker(self) -> str:
        return self.config.get("benchmark", {}).get("ticker", "^NSEI")

    def get_covariate_tickers(self) -> dict[str, str]:
        cov = self.config.get("covariates", {})
        return {
            "global_vix": cov.get("global_vix", "^VIX"),
            "local_index": cov.get("local_index", "^NSEI"),
        }

    def apply_liquidity_filter(self, prices: pd.DataFrame) -> list[str]:
        liq = self.config.get("liquidity", {})
        min_days = liq.get("min_trading_days_pct", 0.95)
        tickers = []
        for col in prices.columns:
            series = prices[col].dropna()
            if len(series) / len(prices) >= min_days:
                tickers.append(col)
        return tickers

    def _ensure_suffix(self, tickers: list[str]) -> list[str]:
        suffix = self.ticker_suffix()
        out = []
        for t in tickers:
            out.append(t if t.endswith(suffix) or t.startswith("^") else f"{t}{suffix}")
        return out
