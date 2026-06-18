"""
Backtest result cache for the dashboard.

Results are expensive to compute (TimesFM inference per step).
We persist them as pickle so the dashboard loads instantly on re-open.

Cache invalidation: delete data/cache/{market}/backtest_result.pkl to force re-run.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "data" / "cache"


def _pkl_path(market: str) -> Path:
    return CACHE_ROOT / market / "backtest_result.pkl"


def save_result(market: str, result: dict[str, Any]) -> None:
    path = _pkl_path(market)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert non-serialisable objects to simpler forms before pickling
    safe = {k: v for k, v in result.items()}
    with path.open("wb") as f:
        pickle.dump(safe, f)


def load_result(market: str) -> dict[str, Any] | None:
    path = _pkl_path(market)
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def result_age(market: str) -> str:
    """Human-readable age of the cached result."""
    path = _pkl_path(market)
    if not path.exists():
        return "not cached"
    import time
    age_s = time.time() - path.stat().st_mtime
    if age_s < 3600:
        return f"{int(age_s // 60)}m ago"
    if age_s < 86400:
        return f"{int(age_s // 3600)}h ago"
    return f"{int(age_s // 86400)}d ago"


@st.cache_resource(show_spinner=False)
def get_engine(market: str):
    """Load config + adapter + engine once per session (cached by Streamlit)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.utils.config import load_config
    from src.market_adapters import get_adapter
    from src.backtest.engine import WalkForwardEngine
    cfg = load_config(market)
    adapter = get_adapter(cfg)
    return WalkForwardEngine(cfg, adapter)


def run_and_cache(
    market: str,
    start: str = "2021-01-01",
    end: str = "2024-12-31",
    step_days: int = 21,
    use_covariates: bool = False,
    progress_placeholder=None,
) -> dict[str, Any]:
    """Run backtest and persist result. Returns result dict."""
    import sys
    sys.path.insert(0, str(ROOT))

    engine = get_engine(market)

    if progress_placeholder:
        progress_placeholder.info(f"Running {market.upper()} backtest… (this takes 1–3 min)")

    result = engine.run(
        start=start,
        end=end,
        step_days=step_days,
        use_covariates=use_covariates,
        verbose=False,
    )
    save_result(market, result)

    if progress_placeholder:
        progress_placeholder.success(f"{market.upper()} backtest complete — {len(result['portfolio_returns'])} steps")

    return result


def ensure_result(
    market: str,
    *,
    force: bool = False,
    start: str = "2021-01-01",
    end: str = "2024-12-31",
    step_days: int = 21,
    progress_placeholder=None,
) -> dict[str, Any] | None:
    """Return cached result or run + cache if missing / forced."""
    if not force:
        cached = load_result(market)
        if cached is not None:
            return cached
    return run_and_cache(
        market, start=start, end=end,
        step_days=step_days, progress_placeholder=progress_placeholder,
    )
