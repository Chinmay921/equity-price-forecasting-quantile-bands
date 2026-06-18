import numpy as np
import pandas as pd

from src.data.features import FeaturePipeline
from src.data.india_features import IndiaFeaturePipeline


def test_lagged_returns_shape():
    fp = FeaturePipeline({})
    idx = pd.date_range("2020-01-01", periods=50, freq="B")
    ret = pd.Series(np.random.randn(50) * 0.01, index=idx)
    lags = fp.lagged_returns(ret)
    assert list(lags.columns) == ["ret_lag_1d", "ret_lag_5d", "ret_lag_10d", "ret_lag_21d"]


def test_return_shrinkage_penalty():
    from src.portfolio.uncertainty_penalties import ReturnShrinkagePenalty

    mu = pd.Series({"A": 0.05, "B": 0.03})
    bw = pd.Series({"A": 0.02, "B": 0.10})
    adj = ReturnShrinkagePenalty(0.5).adjust_returns(mu, bw)
    assert adj["A"] == 0.05 - 0.5 * 0.02
    assert adj["B"] == 0.03 - 0.5 * 0.10


def test_india_high_beta_flag():
    fp = IndiaFeaturePipeline({})
    assert fp.high_beta_sector_flag("HDFCBANK.NS") in (0, 1)
