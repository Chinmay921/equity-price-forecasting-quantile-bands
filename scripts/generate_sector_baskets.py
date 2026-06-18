#!/usr/bin/env python3
"""
Build sector basket return series from downloaded sector ETF prices.

For US: uses the 11 SPDR sector ETFs (XLK, XLF, …) downloaded by download_us_data.py.
For India: uses equal-weight baskets from the Nifty 50 sector mapping.

Output CSVs (log returns, daily):
  data/raw/us/covariates/sector_returns.csv
  data/raw/india/covariates/sector_returns.csv

These are consumed by the feature pipelines as sector momentum inputs.

Usage:
    python scripts/generate_sector_baskets.py [--market us|india|both]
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
from src.market_adapters import get_adapter
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


# ------------------------------------------------------------------
# US: SPDR sector ETF map
# ------------------------------------------------------------------

US_SECTOR_ETFS = {
    "Technology":      "XLK",
    "Financials":      "XLF",
    "Energy":          "XLE",
    "Healthcare":      "XLV",
    "Industrials":     "XLI",
    "ConsumerDisc":    "XLY",
    "ConsumerStaples": "XLP",
    "Utilities":       "XLU",
    "RealEstate":      "XLRE",
    "Materials":       "XLB",
    "Communication":   "XLC",
}


def build_us_sector_baskets(loader: YFinanceLoader, out_dir: Path) -> None:
    """Load SPDR ETF prices, compute log returns, write to sector_returns.csv."""
    frames: dict[str, pd.Series] = {}
    for sector, etf in US_SECTOR_ETFS.items():
        try:
            df = loader.load_cached_prices(etf)
            if "Close" in df.columns:
                ret = np.log(df["Close"] / df["Close"].shift(1)).dropna()
                frames[sector] = ret
                log.info(f"  {sector} ({etf}): {len(ret)} days")
            else:
                log.warning(f"  {etf}: no Close column, skipping")
        except FileNotFoundError:
            log.warning(f"  {etf}: not cached, skipping — run download_us_data.py first")

    if not frames:
        log.error("No sector ETF data found for US. Aborting.")
        return

    sector_df = pd.DataFrame(frames).sort_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sector_returns.csv"
    sector_df.to_csv(out_path)
    log.info(f"US sector baskets written → {out_path}  shape={sector_df.shape}")


# ------------------------------------------------------------------
# India: equal-weight baskets from sector_mapping.json
# ------------------------------------------------------------------

def build_india_sector_baskets(loader: YFinanceLoader, out_dir: Path) -> None:
    """
    Build equal-weight sector baskets from Nifty 50 constituents.
    Groups tickers by sector_mapping.json → mean log-return per sector per day.
    """
    import json
    mapping_path = ROOT / "data/raw/india/metadata/sector_mapping.json"
    if not mapping_path.exists():
        log.error("sector_mapping.json not found. Cannot build India sector baskets.")
        return

    with mapping_path.open() as f:
        mapping = json.load(f)

    ticker_to_sector: dict[str, str] = mapping.get("ticker_to_sector", {})

    # Group tickers by sector
    sector_to_tickers: dict[str, list[str]] = {}
    for ticker, sector in ticker_to_sector.items():
        sector_to_tickers.setdefault(sector, []).append(ticker)

    frames: dict[str, pd.Series] = {}
    for sector, tickers in sector_to_tickers.items():
        if len(tickers) < 2:
            continue  # skip single-stock sectors
        rets: list[pd.Series] = []
        for t in tickers:
            try:
                df = loader.load_cached_prices(t)
                if "Close" in df.columns:
                    rets.append(np.log(df["Close"] / df["Close"].shift(1)).dropna())
            except FileNotFoundError:
                pass
        if rets:
            basket = pd.concat(rets, axis=1).mean(axis=1)
            frames[sector] = basket
            log.info(f"  {sector}: {len(tickers)} tickers → {len(basket)} days")

    if not frames:
        log.error("No India ticker data found. Aborting.")
        return

    sector_df = pd.DataFrame(frames).sort_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sector_returns.csv"
    sector_df.to_csv(out_path)
    log.info(f"India sector baskets written → {out_path}  shape={sector_df.shape}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate sector basket return CSVs")
    p.add_argument("--market", choices=["us", "india", "both"], default="both")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    markets = ["us", "india"] if args.market == "both" else [args.market]

    for market in markets:
        log.info(f"Building sector baskets for {market.upper()}…")
        cfg = load_config(market)
        adapter = get_adapter(cfg)
        loader = YFinanceLoader(adapter)
        out_dir = Path(cfg.get("data", {}).get("root", "./data")) / "raw" / market / "covariates"

        if market == "us":
            build_us_sector_baskets(loader, out_dir)
        else:
            build_india_sector_baskets(loader, out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
