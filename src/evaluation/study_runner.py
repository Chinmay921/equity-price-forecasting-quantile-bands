"""Study A (US), B (India), C (cross-market) runners."""

from __future__ import annotations

from src.backtest.engine import WalkForwardEngine
from src.market_adapters import get_adapter
from src.types import StudyResult
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)

STUDIES = {
    "A": {"market": "us",    "description": "US-only"},
    "B": {"market": "india", "description": "India-only"},
    "C": {"market": None,    "description": "Cross-market comparison"},
}


class StudyRunner:
    def __init__(self, study_id: str) -> None:
        if study_id not in STUDIES:
            raise ValueError(f"Unknown study {study_id}. Choose from {list(STUDIES)}")
        self.study_id = study_id
        self.spec = STUDIES[study_id]

    def run(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        use_covariates: bool = False,
        step_days: int | None = None,
    ) -> StudyResult | list[StudyResult]:
        if self.study_id == "C":
            kw = dict(start=start, end=end, use_covariates=use_covariates, step_days=step_days)
            us = self._run_single("us", **kw)
            india = self._run_single("india", **kw)
            return [us, india, self._compare(us, india)]
        market = self.spec["market"]
        assert market is not None
        return self._run_single(
            market, start=start, end=end,
            use_covariates=use_covariates, step_days=step_days,
        )

    # ------------------------------------------------------------------

    def _run_single(
        self,
        market: str,
        *,
        start: str | None = None,
        end: str | None = None,
        use_covariates: bool = False,
        step_days: int | None = None,
    ) -> StudyResult:
        log.info(f"Study {self.study_id} | market={market}")
        cfg = load_config(market)
        adapter = get_adapter(cfg)
        engine = WalkForwardEngine(cfg, adapter)

        raw = engine.run(
            start=start,
            end=end,
            use_covariates=use_covariates,
            step_days=step_days,
        )

        return StudyResult(
            study_id=self.study_id,
            market=market,
            forecast_metrics=raw.get("forecast_metrics", {}),
            quantile_metrics=raw.get("quantile_metrics", {}),
            portfolio_metrics=raw.get("portfolio_metrics", {}),
            artifacts_path=str(engine.forecaster._cache_dir or ""),
        )

    def _compare(self, us: StudyResult, india: StudyResult) -> StudyResult:
        """Aggregate cross-market metrics for Study C."""
        cross_portfolio: dict[str, float] = {}
        for metric in ["ann_return", "sharpe", "max_drawdown", "information_ratio"]:
            us_v = us.portfolio_metrics.get(metric, 0.0)
            in_v = india.portfolio_metrics.get(metric, 0.0)
            cross_portfolio.update({
                f"us_{metric}": us_v,
                f"india_{metric}": in_v,
                f"delta_{metric}": round(us_v - in_v, 4),
            })

        return StudyResult(
            study_id="C",
            market="cross",
            forecast_metrics={
                "us_sign_hit":   us.forecast_metrics.get("sign_hit", 0.0),
                "india_sign_hit": india.forecast_metrics.get("sign_hit", 0.0),
                "us_mae":   us.forecast_metrics.get("mae", 0.0),
                "india_mae": india.forecast_metrics.get("mae", 0.0),
            },
            quantile_metrics={
                "us_coverage_80":    us.quantile_metrics.get("coverage_80", 0.0),
                "india_coverage_80": india.quantile_metrics.get("coverage_80", 0.0),
            },
            portfolio_metrics=cross_portfolio,
        )
