"""Map quantile band width to adjusted expected returns or covariance."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class UncertaintyPenalty(ABC):
    @abstractmethod
    def adjust_returns(
        self,
        expected: pd.Series,
        band_width: pd.Series,
    ) -> pd.Series:
        ...


class ReturnShrinkagePenalty(UncertaintyPenalty):
    """mu_adj = mu - lambda * band_width."""

    def __init__(self, lambda_band: float = 0.5) -> None:
        self.lambda_band = lambda_band

    def adjust_returns(
        self,
        expected: pd.Series,
        band_width: pd.Series,
    ) -> pd.Series:
        aligned = band_width.reindex(expected.index).fillna(band_width.median())
        return expected - self.lambda_band * aligned


class CovDiagonalInflation:
    """sigma_ii += gamma * band_width^2 (used at optimize time)."""

    def __init__(self, gamma_band: float = 1.0) -> None:
        self.gamma_band = gamma_band

    def inflate(self, cov: pd.DataFrame, band_width: pd.Series) -> pd.DataFrame:
        out = cov.copy()
        for ticker in out.columns:
            if ticker in band_width.index:
                out.loc[ticker, ticker] += self.gamma_band * (band_width[ticker] ** 2)
        return out


def get_penalty(config: dict) -> UncertaintyPenalty:
    unc = config.get("uncertainty", {})
    mode = unc.get("penalty_mode", "return_shrinkage")
    if mode == "return_shrinkage":
        return ReturnShrinkagePenalty(unc.get("lambda_band", 0.5))
    raise ValueError(f"Unsupported penalty_mode: {mode}")
