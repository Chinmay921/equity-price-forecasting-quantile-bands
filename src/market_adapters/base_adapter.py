"""Abstract market adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class BaseMarketAdapter(ABC):
    """Defines universe, benchmark, and covariate contracts per market."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.market = config["market"]

    @abstractmethod
    def get_universe(self, as_of: pd.Timestamp | None = None) -> list[str]:
        """Return tradable tickers (Yahoo format) for the given date."""

    @abstractmethod
    def get_benchmark_ticker(self) -> str:
        """Benchmark index or ETF ticker."""

    @abstractmethod
    def get_covariate_tickers(self) -> dict[str, str]:
        """Named covariate series (e.g. vix, local_index)."""

    @abstractmethod
    def apply_liquidity_filter(self, prices: pd.DataFrame) -> list[str]:
        """Filter universe by liquidity rules."""

    def ticker_suffix(self) -> str:
        """Yahoo suffix for listings (e.g. '.NS' for NSE)."""
        return ""

    def data_paths(self) -> dict[str, str]:
        root = self.config.get("data", {}).get("root", "./data")
        return {
            "raw_prices": f"{root}/raw/{self.market}/prices",
            "raw_covariates": f"{root}/raw/{self.market}/covariates",
            "processed_features": f"{root}/processed/{self.market}/features",
            "cache": f"{root}/cache/{self.market}",
        }
