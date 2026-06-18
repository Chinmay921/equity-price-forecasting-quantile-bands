# API reference (scaffold)

## CLI

```bash
python -m src.cli download --market india
python -m src.cli features --market india
python -m src.cli backtest --market india --study B
python -m src.cli compare --studies A,B,C
```

## Python entry points

```python
from src.utils.config import load_config
from src.market_adapters import get_adapter
from src.backtest.engine import WalkForwardEngine

cfg = load_config("config/india.yaml", portfolio=True)
adapter = get_adapter(cfg)
engine = WalkForwardEngine(cfg, adapter)
results = engine.run()  # NotImplementedError until implemented
```

## Config merge order

1. `config/base.yaml`
2. `config/{market}.yaml`
3. `config/portfolio.yaml` (if `portfolio=True`)
