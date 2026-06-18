"""Data quality checks and liquidity filters applied after download."""

from __future__ import annotations

import pandas as pd


class DataValidator:
    def __init__(self, config: dict) -> None:
        data_cfg = config.get("data", {})
        self.max_missing: float = data_cfg.get("max_missing_pct", 0.05)
        self.min_history: int = data_cfg.get("min_history_days", 300)

    def check_panel(self, prices: pd.DataFrame) -> dict[str, list[str]]:
        """Return dict of issues: missing, short_history."""
        issues: dict[str, list[str]] = {
            "high_missing": [],
            "short_history": [],
        }
        for col in prices.columns:
            s = prices[col]
            if s.isna().mean() > self.max_missing:
                issues["high_missing"].append(col)
            if s.notna().sum() < self.min_history:
                issues["short_history"].append(col)
        return issues

    def validate_panel(
        self,
        prices: pd.DataFrame,
        *,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Drop columns failing history/missing thresholds; forward-fill gaps ≤3 days.

        Returns a cleaned panel of surviving tickers.
        """
        dropped: list[tuple[str, str]] = []
        keep: list[str] = []

        for col in prices.columns:
            series = prices[col].dropna()
            if len(series) < self.min_history:
                dropped.append((col, f"only {len(series)} days"))
                continue
            if prices[col].isna().mean() > self.max_missing:
                dropped.append((col, f"{prices[col].isna().mean():.1%} missing"))
                continue
            keep.append(col)

        if verbose and dropped:
            for name, reason in dropped:
                print(f"  [drop] {name}: {reason}")

        clean = prices[keep].copy()
        clean = clean.ffill(limit=3)
        return clean

    def validate_series(self, series: pd.Series, label: str = "") -> pd.Series:
        if series.isna().all():
            raise ValueError(f"Series {label!r} is all NaN")
        return series.dropna()

    def check_covariate_alignment(
        self,
        prices: pd.DataFrame,
        covariates: dict[str, pd.Series],
        *,
        min_overlap_days: int = 200,
    ) -> dict[str, pd.Series]:
        """Keep only covariates with sufficient overlap with the price panel."""
        price_idx = prices.index
        good: dict[str, pd.Series] = {}
        for name, series in covariates.items():
            overlap = series.dropna().index.intersection(price_idx)
            if len(overlap) >= min_overlap_days:
                good[name] = series.reindex(price_idx).ffill()
        return good

    def assert_no_future_leak(self, features: pd.DataFrame, target: pd.Series) -> None:
        """Sanity check: feature columns must not use positive shifts on target."""
        for col in features.columns:
            if features[col].corr(target.shift(-1)) > 0.99:
                raise ValueError(f"Possible lookahead in feature column: {col}")
