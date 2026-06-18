import pandas as pd

from src.backtest.walker import WalkForwardWalker
from src.market_adapters import get_adapter
from src.utils.config import load_config


def test_walk_forward_windows():
    dates = pd.bdate_range("2018-01-01", periods=400)
    walker = WalkForwardWalker(dates, context_length=252, step_days=10, horizon=10)
    windows = list(walker.windows())
    assert len(windows) > 0
    w = windows[0]
    assert w.train_end <= w.forecast_end


def test_india_adapter_universe():
    cfg = load_config("india")
    adapter = get_adapter(cfg)
    tickers = adapter.get_universe()
    assert len(tickers) > 0
    assert all(t.endswith(".NS") or t.startswith("^") for t in tickers)
