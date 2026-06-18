"""TimesFM 2.5 adapter with optional XReg covariates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.base_forecaster import BaseForecaster
from src.models.quantile_utils import band_width, fix_quantile_crossing
from src.types import ForecastResult

# TimesFM 2.5 fixed quantile output layout (post-compile):
#   Index 0: special internal channel (ignored in our mapping)
#   Index 1..9: quantile levels 0.1, 0.2, ..., 0.9
_TFM_INDEX_TO_LEVEL: dict[int, float] = {i: round(i * 0.1, 1) for i in range(1, 10)}
_TFM_LEVEL_TO_INDEX: dict[float, int] = {v: k for k, v in _TFM_INDEX_TO_LEVEL.items()}


def _interp_quantile(q_vec: np.ndarray, level: float) -> float:
    """
    Interpolate a TimesFM 10-element quantile vector at an arbitrary level in [0.1, 0.9].

    q_vec[i] for i in 1..9 corresponds to quantile level i * 0.1.
    Index 0 is ignored.
    """
    lo_idx = max(1, min(9, int(level * 10)))
    hi_idx = min(9, lo_idx + 1)
    if lo_idx == hi_idx or abs(lo_idx * 0.1 - level) < 1e-9:
        return float(q_vec[lo_idx])
    alpha = (level - lo_idx * 0.1) / 0.1
    return float((1 - alpha) * q_vec[lo_idx] + alpha * q_vec[hi_idx])


class TimesFMAdapter(BaseForecaster):
    """
    Wraps google-research/timesfm TimesFM 2.5 (PyTorch backend).

    Install from GitHub master (pip doesn't carry 2.5 yet):
        cd /tmp && curl -L https://github.com/google-research/timesfm/archive/refs/heads/master.zip -o tfm.zip
        unzip tfm.zip && pip install /tmp/timesfm-master
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self._model = None
        self.tf_cfg = config.get("timesfm", {})
        self._cache_dir: Path | None = None

    # ------------------------------------------------------------------
    # Model lifecycle

    def load(self) -> None:
        try:
            import timesfm
        except ImportError as e:
            raise ImportError(
                "TimesFM not installed. See docs/IMPLEMENTATION_CHECKLIST.md Phase 2."
            ) from e

        model_id = self.tf_cfg.get("model_id", "google/timesfm-2.5-200m-pytorch")
        self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id)
        self._model.compile(
            timesfm.ForecastConfig(
                max_context=self.tf_cfg.get("max_context", 1024),
                max_horizon=self.tf_cfg.get("max_horizon", 256),
                normalize_inputs=self.tf_cfg.get("normalize_inputs", True),
                use_continuous_quantile_head=self.tf_cfg.get(
                    "use_continuous_quantile_head", True
                ),
                fix_quantile_crossing=self.tf_cfg.get("fix_quantile_crossing", True),
            )
        )

    def set_cache_dir(self, path: str | Path) -> None:
        self._cache_dir = Path(path)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public inference API

    def infer(
        self,
        context: np.ndarray,
        horizon: int,
        *,
        dynamic_covariates: dict[str, np.ndarray] | None = None,
        as_of: pd.Timestamp | None = None,
        ticker: str = "",
    ) -> ForecastResult:
        """
        Run one forecast for a single return series.

        context: 1-D array of log returns (length = context_window, e.g. 252)
        horizon: forecast horizon in trading days (5, 10, or 21)
        dynamic_covariates: name → array covering context+horizon (padded externally
            or via _pad_covariate; no future values are used — horizon portion is
            the last known value repeated, satisfying no-look-ahead constraint)

        Returns a ForecastResult with:
          point    = sum of horizon daily log-return point forecasts (cumulative)
          quantiles = dict of cumulative quantile values (same aggregation)
          band_width = q90 - q10 (or configured alternative)
        """
        if self._model is None:
            self.load()

        # Check disk cache first
        cached = self._load_cache(ticker, as_of, horizon)
        if cached is not None:
            return cached

        band_mode = (
            self.config.get("forecast", {}).get("band_width", {}).get("primary", "q90_q10")
        )

        if dynamic_covariates:
            context_len = len(context)
            padded_cov = {
                k: _pad_covariate(v, context_len, horizon)
                for k, v in dynamic_covariates.items()
            }
            point_arr, q_arr = self._run_forecast_with_covariates(
                context, horizon, padded_cov
            )
        else:
            point_arr, q_arr = self._run_forecast(context, horizon)

        # Aggregate over forecast horizon → cumulative log return
        # point_arr: (1, horizon),  q_arr: (1, horizon, 10)
        point_cumul = float(np.sum(point_arr[0]))
        q_cumul = q_arr[0].sum(axis=0)  # (10,) — sum across horizon steps

        quantiles = self._tensor_to_quantile_dict(q_cumul)
        quantiles = fix_quantile_crossing(quantiles)

        result = ForecastResult(
            ticker=ticker,
            as_of=as_of or pd.Timestamp.utcnow(),
            horizon=horizon,
            point=point_cumul,
            quantiles=quantiles,
            band_width=band_width(quantiles, band_mode),
        )
        self._save_cache(result)
        return result

    # ------------------------------------------------------------------
    # Internal forecast dispatch

    def _run_forecast(
        self, context: np.ndarray, horizon: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Call model.forecast(); normalise output to (1, horizon) + (1, horizon, 10).
        """
        point, q_raw = self._model.forecast(horizon=horizon, inputs=[context])
        # point: (batch, horizon), q_raw: (batch, horizon, 10)
        return point, q_raw

    def _run_forecast_with_covariates(
        self,
        context: np.ndarray,
        horizon: int,
        dynamic_covariates: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Call model.forecast_with_covariates(); normalise to same shapes as _run_forecast.

        XReg mode: "xreg + timesfm" (linear on context, TimesFM on residuals).
        Covariate arrays must be length context_len + horizon; horizon portion uses
        last-known values only (no lookahead).
        """
        xreg_mode = self.tf_cfg.get("xreg_mode", "xreg + timesfm")
        points_list, q_list = self._model.forecast_with_covariates(
            inputs=[context.tolist()],
            dynamic_numerical_covariates={
                k: [v.tolist()] for k, v in dynamic_covariates.items()
            },
            xreg_mode=xreg_mode,
        )
        # forecast_with_covariates returns List[array(horizon,)], List[array(horizon, 10)]
        point = np.array(points_list[0])[np.newaxis, :]      # (1, horizon)
        q_arr = np.array(q_list[0])[np.newaxis, :]           # (1, horizon, 10)
        return point, q_arr

    # ------------------------------------------------------------------
    # Quantile mapping

    def _tensor_to_quantile_dict(self, q_vec: np.ndarray) -> dict[float, float]:
        """
        Map a 10-element summed quantile vector to config quantile levels.

        Layout:
          q_vec[0]   — special internal channel, ignored
          q_vec[1]   — 0.1 quantile
          q_vec[2]   — 0.2 quantile
          ...
          q_vec[9]   — 0.9 quantile

        Non-standard levels (e.g. 0.25, 0.75) are linearly interpolated.
        """
        q_vec = np.asarray(q_vec, dtype=float)
        if q_vec.shape[0] != 10:
            return {q: 0.0 for q in self.quantiles}
        return {level: _interp_quantile(q_vec, level) for level in self.quantiles}

    # ------------------------------------------------------------------
    # Forecast cache (JSON per ticker per as_of per horizon)

    def _cache_path(self, ticker: str, as_of: pd.Timestamp | None, horizon: int) -> Path | None:
        if self._cache_dir is None or as_of is None:
            return None
        safe_ticker = ticker.replace(".", "_").replace("^", "idx_")
        return (
            self._cache_dir
            / f"{as_of.strftime('%Y-%m-%d')}_{safe_ticker}_h{horizon}.json"
        )

    def _load_cache(
        self, ticker: str, as_of: pd.Timestamp | None, horizon: int
    ) -> ForecastResult | None:
        path = self._cache_path(ticker, as_of, horizon)
        if path is None or not path.exists():
            return None
        with path.open() as f:
            d = json.load(f)
        return ForecastResult(
            ticker=d["ticker"],
            as_of=pd.Timestamp(d["as_of"]),
            horizon=d["horizon"],
            point=d["point"],
            quantiles={float(k): v for k, v in d["quantiles"].items()},
            band_width=d["band_width"],
            metadata=d.get("metadata", {}),
        )

    def _save_cache(self, result: ForecastResult) -> None:
        path = self._cache_path(result.ticker, result.as_of, result.horizon)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(
                {
                    "ticker": result.ticker,
                    "as_of": str(result.as_of),
                    "horizon": result.horizon,
                    "point": result.point,
                    "quantiles": {str(k): v for k, v in result.quantiles.items()},
                    "band_width": result.band_width,
                    "metadata": result.metadata,
                },
                f,
            )


# ------------------------------------------------------------------
# Helpers


def _pad_covariate(v: np.ndarray, context_len: int, horizon: int) -> np.ndarray:
    """
    Ensure covariate array covers context_len + horizon timesteps.

    If v is longer, take the most recent context_len + horizon values.
    If v is shorter, pad the horizon portion with the last known value (no lookahead).
    """
    needed = context_len + horizon
    v = np.asarray(v, dtype=float)
    if len(v) >= needed:
        return v[-needed:]
    pad_n = needed - len(v)
    pad_val = v[-1] if len(v) > 0 else 0.0
    return np.concatenate([v, np.full(pad_n, pad_val)])
