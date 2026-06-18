from src.market_adapters.base_adapter import BaseMarketAdapter
from src.market_adapters.india_adapter import IndiaMarketAdapter
from src.market_adapters.us_adapter import USMarketAdapter

_ADAPTERS = {
    "india": IndiaMarketAdapter,
    "us": USMarketAdapter,
}


def get_adapter(config: dict) -> BaseMarketAdapter:
    market = config.get("market")
    if market not in _ADAPTERS:
        raise ValueError(f"Unknown market: {market}. Expected one of {list(_ADAPTERS)}")
    return _ADAPTERS[market](config)
