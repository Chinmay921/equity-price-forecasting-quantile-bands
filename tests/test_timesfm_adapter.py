import numpy as np
import pytest

from src.models.quantile_utils import band_width, empirical_coverage, fix_quantile_crossing


def test_band_width_q90_q10():
    q = {0.1: -0.02, 0.25: 0.0, 0.5: 0.01, 0.75: 0.02, 0.9: 0.05}
    assert band_width(q, "q90_q10") == pytest.approx(0.07)


def test_fix_quantile_crossing():
    q = {0.1: 0.03, 0.5: 0.01, 0.9: 0.05}
    fixed = fix_quantile_crossing(q)
    assert fixed[0.1] <= fixed[0.5] <= fixed[0.9]


def test_empirical_coverage():
    r = np.array([0.0, 0.5, 1.0])
    assert empirical_coverage(r, np.array([-1, 0, 0]), np.array([1, 1, 2])) == 1.0
