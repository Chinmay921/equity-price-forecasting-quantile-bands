from src.portfolio.constraints import PortfolioConstraints


def test_constraints_from_config():
    cfg = {
        "optimizer": {"long_only": True},
        "constraints": {"max_weight": 0.08, "top_n": 15},
        "portfolio_overrides": {"max_weight": 0.06, "turnover_limit": 0.2},
    }
    c = PortfolioConstraints.from_config(cfg)
    assert c.max_weight == 0.06
    assert c.top_n == 15
    assert c.turnover_limit == 0.2
