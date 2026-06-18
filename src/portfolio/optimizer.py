"""PyPortfolioOpt mean-variance wrapper."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.portfolio.constraints import PortfolioConstraints
from src.types import PortfolioWeights


class MeanVarianceOptimizer:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.opt_cfg = config.get("optimizer", {})
        self.constraints = PortfolioConstraints.from_config(config)

    def solve(
        self,
        expected_returns: pd.Series,
        cov: pd.DataFrame,
        *,
        as_of: pd.Timestamp,
        prior_weights: dict[str, float] | None = None,
    ) -> PortfolioWeights:
        """
        Run mean-variance optimization (max Sharpe by default).

        Steps:
          1. Top-N pre-selection by adjusted expected return.
          2. EfficientFrontier max_sharpe; fallback → min_volatility if infeasible.
          3. clean_weights() enforces weight bounds from PortfolioConstraints.
          4. Turnover soft-cap via blending with prior weights.
        """
        from pypfopt import EfficientFrontier
        from pypfopt.exceptions import OptimizationError

        raw_mu = expected_returns.copy()

        # --- Top-N pre-selection ---
        top_n = self.constraints.top_n
        if len(raw_mu) > top_n:
            raw_mu = raw_mu.nlargest(top_n)

        tickers = raw_mu.index.tolist()
        sub_cov = _ensure_pd(cov.loc[tickers, tickers])
        sub_cov = _regularise(sub_cov)

        bounds = (self.constraints.min_weight, self.constraints.max_weight)
        rf_daily = self.opt_cfg.get("risk_free_rate", 0.04) / 252
        method = self.opt_cfg.get("method", "max_sharpe")

        weights_raw: dict[str, float] = {}
        try:
            ef = EfficientFrontier(raw_mu, sub_cov, weight_bounds=bounds)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if method == "max_sharpe":
                    ef.max_sharpe(risk_free_rate=rf_daily)
                else:
                    ef.min_volatility()
            weights_raw = ef.clean_weights()
        except (OptimizationError, Exception):
            try:
                ef2 = EfficientFrontier(raw_mu, sub_cov, weight_bounds=bounds)
                ef2.min_volatility()
                weights_raw = ef2.clean_weights()
            except Exception:
                weights_raw = {t: 1.0 / len(tickers) for t in tickers}

        weights_clean = {t: float(w) for t, w in weights_raw.items() if w > 1e-6}

        # Turnover soft-cap: blend toward prior if limit exceeded
        if prior_weights:
            to = _turnover(weights_clean, prior_weights)
            limit = self.constraints.turnover_limit
            if to > limit and to > 0:
                alpha = limit / to
                all_t = set(weights_clean) | set(prior_weights)
                blended = {
                    t: alpha * weights_clean.get(t, 0.0)
                    + (1 - alpha) * prior_weights.get(t, 0.0)
                    for t in all_t
                }
                weights_clean = {t: w for t, w in blended.items() if w > 1e-6}

        return PortfolioWeights(
            as_of=as_of,
            weights=weights_clean,
            expected_returns=raw_mu.to_dict(),
            adjusted_returns=raw_mu.to_dict(),
            turnover=_turnover(weights_clean, prior_weights or {}),
        )


# ------------------------------------------------------------------
# Helpers


def _ensure_pd(cov: pd.DataFrame) -> pd.DataFrame:
    """Add a small ridge to guarantee positive definiteness."""
    arr = cov.values.copy().astype(float)
    min_eig = np.linalg.eigvalsh(arr).min()
    if min_eig < 1e-8:
        arr += (abs(min_eig) + 1e-6) * np.eye(len(arr))
    return pd.DataFrame(arr, index=cov.index, columns=cov.columns)


def _regularise(cov: pd.DataFrame, shrink: float = 0.05) -> pd.DataFrame:
    """Blend sample covariance toward its diagonal for numerical robustness."""
    arr = cov.values
    diag = np.diag(np.diag(arr))
    blended = (1 - shrink) * arr + shrink * diag
    return pd.DataFrame(blended, index=cov.index, columns=cov.columns)


def _turnover(new: dict[str, float], old: dict[str, float]) -> float:
    tickers = set(new) | set(old)
    return 0.5 * sum(abs(new.get(t, 0.0) - old.get(t, 0.0)) for t in tickers)
