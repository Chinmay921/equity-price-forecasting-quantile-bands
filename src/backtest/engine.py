"""Walk-forward backtest: infer → optimize → rebalance → evaluate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backtest.benchmarks import (
    BuyAndHoldBenchmark,
    EqualWeightBenchmark,
    MomentumTopN,
)
from src.backtest.metrics import (
    forecast_mae,
    forecast_rmse,
    sign_hit_ratio,
    quantile_metrics,
)
from src.backtest.walker import WalkForwardWalker
from src.data.loader import YFinanceLoader
from src.data.validator import DataValidator
from src.market_adapters.base_adapter import BaseMarketAdapter
from src.models.timesfm_adapter import TimesFMAdapter, _pad_covariate
from src.portfolio.optimizer import MeanVarianceOptimizer
from src.portfolio.performance import summarize
from src.portfolio.rebalancer import Rebalancer
from src.portfolio.uncertainty_penalties import get_penalty
from src.types import ForecastBatch
from src.utils.logging import get_logger

log = get_logger(__name__)


class WalkForwardEngine:
    """
    Rolling backtest orchestrator.

    One rebalance step:
      1. Slice context window per ticker
      2. TimesFM infer_batch → ForecastBatch
      3. Uncertainty penalty → adjusted returns
      4. MeanVarianceOptimizer → PortfolioWeights
      5. Realise next-horizon returns, accumulate metrics
    """

    def __init__(self, config: dict[str, Any], adapter: BaseMarketAdapter) -> None:
        self.config = config
        self.adapter = adapter
        self.forecaster = TimesFMAdapter(config)
        self.penalty = get_penalty(config)
        self.optimizer = MeanVarianceOptimizer(config)
        self.rebalancer = Rebalancer(config)
        self.primary_horizon = config.get("forecast", {}).get("primary_horizon", 10)
        self.context_length = config.get("forecast", {}).get("context_length", 252)
        self.market = config.get("market", "india")

    # ------------------------------------------------------------------
    # Public entry point

    def run(
        self,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        *,
        use_covariates: bool = False,
        step_days: int | None = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """
        Execute full walk-forward backtest.

        Args:
            start: backtest start date (defaults to data start + context_length).
            end:   backtest end date (defaults to data end - primary_horizon).
            use_covariates: pass benchmark + VIX as XReg covariates to TimesFM.
            step_days: rebalance frequency in trading days (overrides config).
            verbose: log progress every 10 steps.

        Returns dict with keys:
            portfolio_returns, weights_history, forecast_records,
            benchmark_returns, forecast_metrics, quantile_metrics,
            portfolio_metrics, benchmark_metrics
        """
        # ---- 1. Load & validate price panel ----------------------------
        log.info(f"[{self.market}] Loading price panel…")
        loader = YFinanceLoader(self.adapter)
        validator = DataValidator(self.config)

        all_tickers = self.adapter.get_universe()
        raw_prices = _load_price_panel(loader, all_tickers)
        returns_panel = _build_returns_panel(raw_prices)

        # Apply adapter liquidity filter then data validator
        clean_tickers = self.adapter.apply_liquidity_filter(raw_prices)
        returns_panel = returns_panel[
            [t for t in clean_tickers if t in returns_panel.columns]
        ]
        returns_panel = validator.validate_panel(returns_panel).dropna(how="all", axis=1)
        tickers = returns_panel.columns.tolist()
        log.info(f"[{self.market}] Universe after validation: {len(tickers)} tickers")

        # ---- 2. Load benchmark & covariate series ----------------------
        bench_ticker = self.adapter.get_benchmark_ticker()
        bench_prices = _safe_load(loader, bench_ticker)
        bench_returns = (
            _log_returns(bench_prices["Close"].dropna())
            if not bench_prices.empty
            else pd.Series(dtype=float)
        )

        vix_series: pd.Series = pd.Series(dtype=float)
        sector_returns: pd.DataFrame = pd.DataFrame()
        if use_covariates:
            cov_tickers = self.adapter.get_covariate_tickers()
            vix_key = next((k for k in cov_tickers if "vix" in k.lower()), None)
            if vix_key:
                vix_prices = _safe_load(loader, cov_tickers[vix_key])
                if not vix_prices.empty:
                    vix_series = vix_prices["Close"].dropna()
            # Load pre-built sector basket returns if available
            sector_csv = (
                Path(self.config.get("data", {}).get("root", "./data"))
                / "raw" / self.market / "covariates" / "sector_returns.csv"
            )
            if sector_csv.exists():
                sector_returns = pd.read_csv(sector_csv, index_col=0, parse_dates=True)
                sector_returns.index = pd.to_datetime(sector_returns.index, errors="coerce")
                sector_returns = sector_returns[sector_returns.index.notna()]
                sector_returns.index = (
                    sector_returns.index.tz_localize(None)
                    if sector_returns.index.tz is not None
                    else sector_returns.index
                )
                log.info(f"[{self.market}] Loaded sector returns: {sector_returns.shape[1]} baskets")

        # ---- 3. Date filtering -----------------------------------------
        if start:
            returns_panel = returns_panel.loc[pd.Timestamp(start):]
        if end:
            returns_panel = returns_panel.loc[: pd.Timestamp(end)]

        trading_dates = returns_panel.index
        if len(trading_dates) < self.context_length + self.primary_horizon + 10:
            raise ValueError(
                f"Insufficient trading days ({len(trading_dates)}) for "
                f"context={self.context_length} + horizon={self.primary_horizon}."
            )

        # ---- 4. Set up forecaster cache --------------------------------
        cache_dir = (
            Path(self.config.get("data", {}).get("root", "./data"))
            / "cache"
            / self.market
            / "forecasts"
        )
        self.forecaster.set_cache_dir(cache_dir)
        log.info(f"[{self.market}] Loading TimesFM model…")
        self.forecaster.load()

        # ---- 5. Walk-forward loop --------------------------------------
        sd = step_days or self.config.get("backtest", {}).get("step_days", 5)
        walker = WalkForwardWalker(
            trading_dates,
            context_length=self.context_length,
            step_days=sd,
            horizon=self.primary_horizon,
        )
        benchmarks = _build_benchmarks(self.config, self.adapter)

        portfolio_returns: list[tuple[pd.Timestamp, float]] = []
        bench_port_returns: dict[str, list[tuple[pd.Timestamp, float]]] = {
            b.name: [] for b in benchmarks
        }
        weights_history: dict[str, dict[str, float]] = {}
        forecast_records: list[dict] = []
        prev_weights: dict[str, float] = {}

        windows = list(walker.windows())
        log.info(
            f"[{self.market}] Walk-forward: {len(windows)} steps | "
            f"step={sd}d | horizon={self.primary_horizon}d"
        )

        for step_i, window in enumerate(windows):
            as_of = window.as_of
            ctx_slice = returns_panel.loc[window.train_start: window.as_of]
            realized_slice = returns_panel.loc[as_of: window.forecast_end]

            if len(realized_slice) < 2:
                continue

            # Tickers with enough context at this step
            min_ctx = max(50, self.context_length // 4)
            available = [
                t for t in tickers if ctx_slice[t].notna().sum() >= min_ctx
            ]
            if len(available) < 3:
                continue

            contexts = {
                t: ctx_slice[t].dropna().values[-self.context_length:]
                for t in available
            }

            # Optional XReg covariates (bench_ret + VIX + top-2 sector baskets)
            cov_per_ticker: dict[str, dict[str, np.ndarray]] | None = None
            if use_covariates and not bench_returns.empty:
                bench_ctx = (
                    bench_returns.reindex(ctx_slice.index).fillna(0).values
                )[-self.context_length:]
                cov_per_ticker = {
                    t: {
                        "bench_ret": _pad_covariate(
                            bench_ctx, len(bench_ctx), self.primary_horizon
                        )
                    }
                    for t in available
                }
                if not vix_series.empty:
                    vix_ctx = (
                        vix_series.reindex(ctx_slice.index).ffill().values
                    )[-self.context_length:]
                    for t in available:
                        cov_per_ticker[t]["vix"] = _pad_covariate(
                            vix_ctx, len(vix_ctx), self.primary_horizon
                        )
                # Add top-2 sector baskets by trailing variance (most volatile = most informative)
                if not sector_returns.empty:
                    sector_ctx = sector_returns.reindex(ctx_slice.index).ffill().dropna(how="all")
                    if not sector_ctx.empty:
                        top2_sectors = (
                            sector_ctx.tail(self.context_length).var()
                            .nlargest(2).index.tolist()
                        )
                        for i, col in enumerate(top2_sectors):
                            s_ctx = sector_ctx[col].fillna(0).values[-self.context_length:]
                            for t in available:
                                cov_per_ticker[t][f"sector_{i}"] = _pad_covariate(
                                    s_ctx, len(s_ctx), self.primary_horizon
                                )

            # TimesFM batch inference
            try:
                batch: ForecastBatch = self.forecaster.infer_batch(
                    contexts,
                    self.primary_horizon,
                    as_of=as_of,
                    covariates=cov_per_ticker,
                )
            except Exception as exc:
                log.warning(f"  step {step_i} inference failed: {exc}")
                continue

            # Record forecast vs realized for metric computation
            for res in batch.results:
                if res.ticker not in realized_slice.columns:
                    continue
                realized_cumret = float(realized_slice[res.ticker].sum())
                forecast_records.append({
                    "as_of": as_of,
                    "ticker": res.ticker,
                    "point": res.point,
                    "realized": realized_cumret,
                    "band_width": res.band_width,
                    **{f"q{int(q * 100)}": v for q, v in res.quantiles.items()},
                })

            # Build return + uncertainty Series
            exp_ret = pd.Series({r.ticker: r.point for r in batch.results})
            band_w = pd.Series({r.ticker: r.band_width for r in batch.results})

            # Apply uncertainty penalty → adjusted expected returns
            adj_ret = self.penalty.adjust_returns(exp_ret, band_w)

            # Rolling covariance matrix
            cov_df = _rolling_cov(ctx_slice[available], self.context_length)

            # Optimize
            try:
                port_weights = self.optimizer.solve(
                    adj_ret, cov_df, as_of=as_of, prior_weights=prev_weights
                )
            except Exception as exc:
                log.warning(f"  step {step_i} optimizer failed: {exc}")
                continue

            weights_history[str(as_of.date())] = port_weights.weights

            # Realized portfolio return (net of transaction costs)
            port_ret = _portfolio_realized_return(
                port_weights.weights,
                realized_slice,
                prev_weights,
                self.rebalancer,
                bench_returns=bench_returns,
            )
            portfolio_returns.append((as_of, port_ret))

            # Benchmark returns
            for bm in benchmarks:
                bm_w = bm.weights(as_of, available, ctx_slice)
                bm_ret = _portfolio_realized_return(
                    bm_w, realized_slice, {}, self.rebalancer,
                    bench_returns=bench_returns,
                )
                bench_port_returns[bm.name].append((as_of, bm_ret))

            prev_weights = port_weights.weights

            if verbose and step_i % 10 == 0:
                n_pos = sum(1 for w in port_weights.weights.values() if w > 0)
                log.info(
                    f"  step {step_i}/{len(windows)} | {as_of.date()} | "
                    f"positions={n_pos} | turnover={port_weights.turnover:.3f}"
                )

        # ---- 6. Aggregate metrics --------------------------------------
        port_series = _to_series(portfolio_returns)
        bench_series_map = {
            name: _to_series(vals)
            for name, vals in bench_port_returns.items()
        }

        fcast_df = pd.DataFrame(forecast_records).dropna(subset=["realized", "point"])

        forecast_mets: dict[str, float] = {}
        quantile_mets: dict[str, float] = {}
        if not fcast_df.empty:
            y_t = fcast_df["realized"].values
            y_p = fcast_df["point"].values
            forecast_mets = {
                "mae": round(float(forecast_mae(y_t, y_p)), 6),
                "rmse": round(float(forecast_rmse(y_t, y_p)), 6),
                "sign_hit": round(float(sign_hit_ratio(y_t, y_p)), 3),
                "n_forecasts": len(fcast_df),
            }
            if "q10" in fcast_df.columns and "q90" in fcast_df.columns:
                qm = quantile_metrics(y_t, fcast_df["q10"].values, fcast_df["q90"].values)
                quantile_mets = {
                    "coverage_80": round(qm["coverage"], 3),
                    "avg_band_80": round(qm["avg_band_width"], 6),
                }

        # Periods per year: each step covers primary_horizon trading days
        ppy = max(1, round(252 / self.primary_horizon))

        portfolio_mets: dict[str, float] = (
            {k: round(v, 4) for k, v in summarize(port_series, periods_per_year=ppy).items()}
            if not port_series.empty
            else {}
        )
        if not port_series.empty:
            bm_ref = next(iter(bench_series_map.values()), pd.Series(dtype=float))
            if not bm_ref.empty:
                from src.portfolio.performance import information_ratio
                bm_aligned = bm_ref.reindex(port_series.index).fillna(0)
                portfolio_mets["information_ratio"] = round(
                    information_ratio(port_series, bm_aligned), 3
                )

        benchmark_mets = {
            name: {k: round(v, 4) for k, v in summarize(s, periods_per_year=ppy).items()}
            for name, s in bench_series_map.items()
            if not s.empty
        }

        log.info(
            f"[{self.market}] Done | steps={len(portfolio_returns)} | "
            f"ann_return={portfolio_mets.get('ann_return', 0):.3f} | "
            f"sharpe={portfolio_mets.get('sharpe', 0):.3f}"
        )

        return {
            "market": self.market,
            "portfolio_returns": port_series,
            "weights_history": weights_history,
            "forecast_records": fcast_df,
            "benchmark_returns": bench_series_map,
            "forecast_metrics": forecast_mets,
            "quantile_metrics": quantile_mets,
            "portfolio_metrics": portfolio_mets,
            "benchmark_metrics": benchmark_mets,
        }


# ------------------------------------------------------------------
# Private helpers


def _load_price_panel(loader: YFinanceLoader, tickers: list[str]) -> pd.DataFrame:
    """Load Close price panel from cached CSVs."""
    frames: dict[str, pd.Series] = {}
    for t in tickers:
        try:
            df = loader.load_cached_prices(t)
            if "Close" in df.columns and df["Close"].notna().sum() > 100:
                frames[t] = df["Close"]
        except FileNotFoundError:
            pass
    if not frames:
        raise FileNotFoundError("No cached price files found. Run the download script first.")
    panel = pd.DataFrame(frames)
    panel.index = pd.to_datetime(panel.index)
    return panel.sort_index()


def _build_returns_panel(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1))


def _log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def _safe_load(loader: YFinanceLoader, ticker: str) -> pd.DataFrame:
    try:
        return loader.load_cached_prices(ticker)
    except FileNotFoundError:
        return pd.DataFrame()


def _rolling_cov(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Sample covariance from the most recent *window* rows."""
    sub = returns.dropna(how="all").tail(window).dropna(axis=1, how="any")
    if sub.shape[0] < 30 or sub.shape[1] < 2:
        n = len(returns.columns)
        return pd.DataFrame(
            np.eye(n) * 1e-4, index=returns.columns, columns=returns.columns
        )
    cov = sub.cov()
    cov = cov.reindex(index=returns.columns, columns=returns.columns).fillna(0)
    np.fill_diagonal(cov.values, np.maximum(np.diag(cov.values), 1e-6))
    return cov


def _portfolio_realized_return(
    weights: dict[str, float],
    realized_slice: pd.DataFrame,
    prev_weights: dict[str, float],
    rebalancer: Rebalancer,
    bench_returns: pd.Series | None = None,
) -> float:
    """Cumulative portfolio log-return over the horizon, net of transaction costs."""
    if not weights or realized_slice.empty:
        return 0.0
    ret = 0.0
    for t, w in weights.items():
        if t in realized_slice.columns:
            ret += w * float(realized_slice[t].sum())
        elif bench_returns is not None:
            # Fallback for index/benchmark tickers not in the equity panel
            aligned = bench_returns.reindex(realized_slice.index).fillna(0)
            ret += w * float(aligned.sum())
    to = rebalancer.turnover(prev_weights, weights)
    cost = rebalancer.cost_bps / 10_000 * to
    return ret - cost


def _to_series(records: list[tuple[pd.Timestamp, float]]) -> pd.Series:
    if not records:
        return pd.Series(dtype=float)
    dates, vals = zip(*records)
    return pd.Series(list(vals), index=pd.DatetimeIndex(dates), name="return")


def _build_benchmarks(config: dict, adapter: BaseMarketAdapter):
    specs = config.get("benchmarks", ["equal_weight", "momentum_top_n"])
    bms = []
    for name in specs:
        if name == "equal_weight":
            bms.append(EqualWeightBenchmark())
        elif name == "buy_and_hold_benchmark":
            bms.append(BuyAndHoldBenchmark(adapter.get_benchmark_ticker()))
        elif name == "momentum_top_n":
            bms.append(MomentumTopN(
                n=config.get("constraints", {}).get("top_n", 10),
                lookback=20,
            ))
    return bms
