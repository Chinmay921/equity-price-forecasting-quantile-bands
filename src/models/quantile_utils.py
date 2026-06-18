"""Quantile band utilities and calibration helpers."""

from __future__ import annotations

import numpy as np


def band_width(quantiles: dict[float, float], mode: str = "q90_q10") -> float:
    """Compute uncertainty bandwidth from quantile dict."""
    if mode == "q90_q10":
        return quantiles[0.9] - quantiles[0.1]
    if mode == "q75_q25":
        return quantiles[0.75] - quantiles[0.25]
    raise ValueError(f"Unknown band mode: {mode}")


def parse_timesfm_quantiles(
    quantile_tensor: np.ndarray,
    quantile_levels: list[float],
) -> dict[float, float]:
    """
    Map a TimesFM 2.5 quantile vector to a level→value dict.

    TimesFM 2.5 output layout (axis=-1, 10 elements):
      Index 0: special internal channel (ignored)
      Index 1..9: quantile levels 0.1, 0.2, ..., 0.9

    quantile_tensor: shape (..., 10) — pass a 1-D slice for one horizon step,
        or a (horizon, 10) matrix for cumulative aggregation done externally.
    """
    from src.models.timesfm_adapter import _interp_quantile

    q_vec = np.asarray(quantile_tensor, dtype=float)
    if q_vec.ndim > 1:
        q_vec = q_vec.sum(axis=0)  # aggregate horizon steps → (10,)
    return {level: _interp_quantile(q_vec, level) for level in quantile_levels}


def empirical_coverage(
    realized: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of realized values inside [lower, upper]."""
    inside = (realized >= lower) & (realized <= upper)
    return float(np.mean(inside))


def fix_quantile_crossing(quantiles: dict[float, float]) -> dict[float, float]:
    """Enforce monotonicity q10 <= q25 <= ... <= q90."""
    keys = sorted(quantiles.keys())
    vals = [quantiles[k] for k in keys]
    for i in range(1, len(vals)):
        vals[i] = max(vals[i], vals[i - 1])
    return dict(zip(keys, vals))
