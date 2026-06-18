#!/usr/bin/env python3
"""
TimesFM 2.5 validation script.

Runs inference on a small subset of India tickers and reports:
  - Point forecast MAE, RMSE, sign hit-ratio
  - Quantile coverage at 80% (q10–q90) and 50% (q25–q75) intervals
  - Average band width

Usage:
    python scripts/validate_timesfm.py [--tickers RELIANCE.NS TCS.NS] [--horizon 10]
    python scripts/validate_timesfm.py --no-covariates   # skip XReg for speed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import YFinanceLoader
from src.data.india_features import IndiaFeaturePipeline
from src.models.timesfm_adapter import TimesFMAdapter, _pad_covariate
from src.backtest.metrics import forecast_mae, forecast_rmse, sign_hit_ratio, quantile_metrics
from src.utils.config import load_config
from src.market_adapters import get_adapter
from src.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate TimesFM 2.5 forecasts")
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--horizon", type=int, default=10, help="Forecast horizon in trading days")
    p.add_argument("--context", type=int, default=252, help="Context window in trading days")
    p.add_argument("--walk-steps", type=int, default=20, help="Number of walk-forward steps")
    p.add_argument("--no-covariates", action="store_true", help="Skip XReg covariates (faster)")
    return p.parse_args()


def build_covariate_arrays(
    as_of_idx: int,
    returns_df: pd.DataFrame,
    vix: pd.Series,
    context: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    """Build covariate arrays for the context window padded to context+horizon."""
    start = max(0, as_of_idx - context)
    end = as_of_idx  # last known index (no future)
    slice_ = returns_df.iloc[start:end]

    covs: dict[str, np.ndarray] = {}
    if "nifty_ret" in slice_.columns:
        raw = slice_["nifty_ret"].values
        covs["nifty_ret"] = _pad_covariate(raw, len(raw), horizon)
    if "vix" in slice_.columns:
        raw = slice_["vix"].values
        covs["vix"] = _pad_covariate(raw, len(raw), horizon)
    return covs


def run_walk_forward(
    adapter: TimesFMAdapter,
    ticker: str,
    loader: YFinanceLoader,
    cfg: dict,
    *,
    horizon: int,
    context: int,
    n_steps: int,
    use_covariates: bool,
) -> dict:
    """Run walk-forward validation for one ticker."""
    pipeline = IndiaFeaturePipeline(cfg)

    ohlcv = loader.load_cached_prices(ticker)
    nsei = loader.load_cached_prices("^NSEI")
    vix_df = loader.load_cached_prices("^VIX")

    close = ohlcv["Close"].dropna()
    returns = pipeline.log_returns(close).dropna()
    nifty_ret = pipeline.log_returns(nsei["Close"]).dropna()
    vix_series = vix_df["Close"].dropna()

    # Align on common dates
    common_idx = returns.index.intersection(nifty_ret.index).intersection(vix_series.index)
    returns = returns.loc[common_idx]
    nifty_ret = nifty_ret.loc[common_idx]
    vix_series = vix_series.loc[common_idx]

    ret_arr = returns.values
    n = len(ret_arr)

    if n < context + horizon + 10:
        log.warning(f"{ticker}: not enough data ({n} rows). Skipping.")
        return {}

    # Walk-forward: step every (horizon) days from (n - n_steps*horizon) onward
    step_indices = list(range(
        max(context, n - n_steps * horizon - horizon),
        n - horizon,
        horizon,
    ))[:n_steps]

    y_true_list, y_pred_list = [], []
    lower_80_list, upper_80_list = [], []
    lower_50_list, upper_50_list = [], []

    # Build a simple covariate DataFrame for alignment
    cov_df = pd.DataFrame({
        "nifty_ret": nifty_ret.values,
        "vix": vix_series.values,
    }, index=common_idx)

    for i in step_indices:
        ctx = ret_arr[max(0, i - context): i]
        if len(ctx) < 50:
            continue

        # Realized cumulative return over horizon
        if i + horizon > n:
            break
        realized = float(np.sum(ret_arr[i: i + horizon]))

        cov_arrays: dict[str, np.ndarray] | None = None
        if use_covariates:
            raw_cov = cov_df.iloc[max(0, i - context): i]
            cov_arrays = {
                col: _pad_covariate(raw_cov[col].values, len(raw_cov), horizon)
                for col in raw_cov.columns
            }

        result = adapter.infer(
            ctx, horizon,
            dynamic_covariates=cov_arrays,
            as_of=common_idx[i],
            ticker=ticker,
        )

        y_true_list.append(realized)
        y_pred_list.append(result.point)
        lower_80_list.append(result.quantiles.get(0.1, 0.0))
        upper_80_list.append(result.quantiles.get(0.9, 0.0))
        lower_50_list.append(result.quantiles.get(0.25, 0.0))
        upper_50_list.append(result.quantiles.get(0.75, 0.0))

    if not y_true_list:
        return {}

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    lo80 = np.array(lower_80_list)
    hi80 = np.array(upper_80_list)
    lo50 = np.array(lower_50_list)
    hi50 = np.array(upper_50_list)

    qm80 = quantile_metrics(y_true, lo80, hi80)
    qm50 = quantile_metrics(y_true, lo50, hi50)

    return {
        "ticker": ticker,
        "n_steps": len(y_true_list),
        "mae": round(forecast_mae(y_true, y_pred), 6),
        "rmse": round(forecast_rmse(y_true, y_pred), 6),
        "sign_hit": round(sign_hit_ratio(y_true, y_pred), 3),
        "coverage_80": round(qm80["coverage"], 3),
        "avg_band_80": round(qm80["avg_band_width"], 5),
        "coverage_50": round(qm50["coverage"], 3),
        "avg_band_50": round(qm50["avg_band_width"], 5),
    }


def main() -> int:
    args = parse_args()
    cfg = load_config("india")
    market_adapter = get_adapter(cfg)
    loader = YFinanceLoader(market_adapter)

    cache_dir = (
        Path(cfg.get("data", {}).get("root", "./data")) / "cache" / "india" / "forecasts"
    )
    model_adapter = TimesFMAdapter(cfg)
    model_adapter.set_cache_dir(cache_dir)

    log.info("Loading TimesFM 2.5 model…")
    model_adapter.load()
    log.info("Model loaded.")

    rows = []
    for ticker in args.tickers:
        log.info(f"Validating {ticker} | horizon={args.horizon}d | steps={args.walk_steps}")
        try:
            row = run_walk_forward(
                model_adapter, ticker, loader, cfg,
                horizon=args.horizon,
                context=args.context,
                n_steps=args.walk_steps,
                use_covariates=not args.no_covariates,
            )
            if row:
                rows.append(row)
                log.info(
                    f"  {ticker} → MAE={row['mae']:.5f} | sign_hit={row['sign_hit']:.3f} "
                    f"| cov_80={row['coverage_80']:.3f} | cov_50={row['coverage_50']:.3f}"
                )
        except Exception as exc:
            log.error(f"  {ticker} failed: {exc}")

    if rows:
        print("\n=== TimesFM Validation Results ===")
        df = pd.DataFrame(rows).set_index("ticker")
        print(df.to_string())
        print(f"\nTarget coverage: 80% interval → ~0.80, 50% interval → ~0.50")
    else:
        print("No results produced.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
