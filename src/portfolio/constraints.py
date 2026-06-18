"""Portfolio constraints: long-only, caps, turnover, top-N."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PortfolioConstraints:
    long_only: bool = True
    max_weight: float = 0.10
    min_weight: float = 0.0
    top_n: int = 20
    turnover_limit: float = 0.35

    @classmethod
    def from_config(cls, config: dict) -> PortfolioConstraints:
        c = config.get("constraints", {})
        market_overrides = config.get("portfolio_overrides", {})
        return cls(
            long_only=config.get("optimizer", {}).get("long_only", True),
            max_weight=market_overrides.get("max_weight", c.get("max_weight", 0.10)),
            min_weight=c.get("min_weight", 0.0),
            top_n=c.get("top_n", 20),
            turnover_limit=market_overrides.get(
                "turnover_limit", c.get("turnover_limit", 0.35)
            ),
        )
