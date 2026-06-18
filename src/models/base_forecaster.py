"""Abstract forecaster interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from src.types import ForecastBatch, ForecastResult


class BaseForecaster(ABC):
    """
    Rolling inference contract (not gradient training).

    Subclasses implement ``infer`` for a single series at one as_of date.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.horizons = config.get("forecast", {}).get("horizons", [5, 10, 21])
        self.quantiles = config.get("forecast", {}).get("quantiles", [0.1, 0.25, 0.5, 0.75, 0.9])

    @abstractmethod
    def load(self) -> None:
        """Load pretrained model weights."""

    @abstractmethod
    def infer(
        self,
        context: np.ndarray,
        horizon: int,
        *,
        dynamic_covariates: dict[str, np.ndarray] | None = None,
        as_of: pd.Timestamp | None = None,
        ticker: str = "",
    ) -> ForecastResult:
        """Run one forecast on a single series."""

    def infer_batch(
        self,
        contexts: dict[str, np.ndarray],
        horizon: int,
        *,
        as_of: pd.Timestamp,
        covariates: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> ForecastBatch:
        results = []
        for ticker, ctx in contexts.items():
            dc = covariates.get(ticker) if covariates else None
            results.append(
                self.infer(ctx, horizon, dynamic_covariates=dc, as_of=as_of, ticker=ticker)
            )
        return ForecastBatch(as_of=as_of, horizon=horizon, results=results)
