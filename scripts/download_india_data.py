#!/usr/bin/env python3
"""Bulk download NSE tickers + benchmark + covariates via yfinance.

Usage:
    python scripts/download_india_data.py [--start 2020-01-01] [--end 2025-01-01] [--refresh]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import YFinanceLoader
from src.data.validator import DataValidator
from src.market_adapters import get_adapter
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download India equity data")
    p.add_argument("--start", default="2018-01-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end", default="2025-01-01", help="End date YYYY-MM-DD")
    p.add_argument("--refresh", action="store_true", help="Force re-download cached files")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config("india")
    adapter = get_adapter(cfg)
    loader = YFinanceLoader(adapter)
    validator = DataValidator(cfg)

    tickers = adapter.get_universe()
    if not tickers:
        log.error("No tickers found. Check data/raw/india/metadata/nifty50_constituents.json")
        return 1

    log.info(f"Downloading {len(tickers)} India tickers: {args.start} → {args.end}")
    price_data = loader.fetch_history(
        tickers, start=args.start, end=args.end, force_refresh=args.refresh
    )
    log.info(f"Downloaded {len(price_data)} tickers successfully")

    # Covariates: benchmark + VIX
    cov_tickers = adapter.get_covariate_tickers()
    log.info(f"Downloading covariates: {list(cov_tickers.values())}")
    cov_data = loader.fetch_history(
        list(cov_tickers.values()), start=args.start, end=args.end,
        force_refresh=args.refresh,
    )
    log.info(f"Downloaded {len(cov_data)} covariate series")

    # Validation report
    import pandas as pd
    if price_data:
        panel = pd.concat(
            {t: df["Close"] for t, df in price_data.items() if "Close" in df.columns},
            axis=1,
        )
        issues = validator.check_panel(panel)
        if issues["high_missing"]:
            log.warning(f"High missing data: {issues['high_missing']}")
        if issues["short_history"]:
            log.warning(f"Short history: {issues['short_history']}")

    log.info(f"Data saved to: {adapter.data_paths()['raw_prices']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
