"""yfinance data ingestion with retry and market suffix handling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from src.market_adapters.base_adapter import BaseMarketAdapter


class YFinanceLoader:
    """Download and cache OHLCV panels."""

    _RETRY_DELAYS = (2, 5, 10)

    def __init__(self, adapter: BaseMarketAdapter) -> None:
        self.adapter = adapter
        self.paths = adapter.data_paths()

    def fetch_history(
        self,
        tickers: list[str],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        *,
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch OHLCV for each ticker, cache each to CSV, return dict of DataFrames.

        Skips already-cached tickers unless force_refresh=True.
        """
        import yfinance as yf

        results: dict[str, pd.DataFrame] = {}
        to_download: list[str] = []

        for ticker in tickers:
            cache_path = self._cache_path(ticker)
            if not force_refresh and cache_path.exists():
                results[ticker] = self._read_cache(cache_path)
            else:
                to_download.append(ticker)

        if not to_download:
            return results

        # Batch download (yfinance handles multi-ticker efficiently)
        batch_size = 50
        for i in range(0, len(to_download), batch_size):
            batch = to_download[i : i + batch_size]
            batch_data = self._download_with_retry(
                batch, start=str(start), end=str(end), interval=interval
            )
            for ticker in batch:
                df = self._extract_ticker(batch_data, ticker, len(batch))
                if df is not None and not df.empty:
                    self.save_prices(ticker, df)
                    results[ticker] = df

        return results

    def _download_with_retry(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str,
    ) -> pd.DataFrame:
        import yfinance as yf

        last_exc: Exception | None = None
        for delay in (0, *self._RETRY_DELAYS):
            if delay:
                time.sleep(delay)
            try:
                data = yf.download(
                    tickers,
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
                return data
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"yfinance download failed after retries: {last_exc}") from last_exc

    @staticmethod
    def _extract_ticker(data: pd.DataFrame, ticker: str, n_tickers: int) -> pd.DataFrame | None:
        """Pull single-ticker OHLCV slice from yfinance multi-ticker output."""
        if data is None or data.empty:
            return None

        if n_tickers == 1:
            # Single ticker: columns are flat (Open, High, Low, Close, Volume)
            df = data.copy()
            df.index = pd.to_datetime(df.index)
            return df

        # Multi-ticker: columns are MultiIndex (field, ticker)
        if not isinstance(data.columns, pd.MultiIndex):
            return None

        try:
            df = data.xs(ticker, axis=1, level=1).copy()
            df.index = pd.to_datetime(df.index)
            return df
        except KeyError:
            return None

    def load_cached_prices(self, ticker: str) -> pd.DataFrame:
        """Load single ticker from data/raw/{market}/prices/{ticker}.csv."""
        path = self._cache_path(ticker)
        if not path.exists():
            raise FileNotFoundError(path)
        return self._read_cache(path)

    def save_prices(self, ticker: str, df: pd.DataFrame) -> Path:
        out_dir = Path(self.paths["raw_prices"])
        out_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(ticker)
        df.to_csv(path)
        return path

    def fetch_single(
        self,
        ticker: str,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        *,
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Convenience wrapper for one ticker."""
        result = self.fetch_history(
            [ticker], start=start, end=end,
            interval=interval, force_refresh=force_refresh,
        )
        return result.get(ticker, pd.DataFrame())

    # ------------------------------------------------------------------
    # Helpers

    def _cache_path(self, ticker: str) -> Path:
        safe = ticker.replace(".", "_").replace("^", "idx_")
        return Path(self.paths["raw_prices"]) / f"{safe}.csv"

    @staticmethod
    def _read_cache(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, index_col=0)
        # yfinance batch downloads sometimes emit a stray "Ticker" header row — drop it
        df = df[~df.index.astype(str).str.strip().isin(["Ticker", "Price"])]
        # Try ISO-8601 first (covers "2024-01-02" and "2024-01-02 00:00:00+05:30")
        try:
            idx = pd.to_datetime(df.index, format="mixed", utc=False, errors="coerce")
        except TypeError:
            idx = pd.to_datetime(df.index, utc=False, errors="coerce")
        df.index = idx
        df = df[df.index.notna()]
        df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
