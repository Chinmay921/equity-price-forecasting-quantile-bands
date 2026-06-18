# Architecture

## Design principles

1. **One engine, two adapters** — shared forecast → portfolio → backtest pipeline; only universe, covariates, and constraints differ.
2. **Rolling inference** — TimesFM is pretrained; each rebalance runs inference on a 252-day context, not gradient training per stock.
3. **No lookahead** — covariates at horizon must be knowable at rebalance (lagged VIX, persisted sector signals, etc.).
4. **Log returns** — target for forecasting; portfolio layer consumes expected returns and band widths.

## Module map

| Module | Responsibility |
|--------|----------------|
| `src/market_adapters/` | Market-specific universe, benchmark, covariate specs |
| `src/data/` | Download, feature engineering, validation |
| `src/models/` | TimesFM wrapper, quantile utilities, forecast DTOs |
| `src/portfolio/` | Uncertainty penalties, optimizer, rebalance |
| `src/backtest/` | Walk-forward engine, metrics, baselines |
| `src/evaluation/` | Study A/B/C runners |
| `src/utils/` | Config, logging, parallel, viz |

## Data flow (one rebalance step)

```
1. adapter.get_universe(as_of_date)
2. loader.fetch_panel(tickers, end=as_of)
3. features.build_panel(ohlcv, covariates) → per-ticker series
4. forecaster.infer(context, horizon, covariates_future) → ForecastResult
5. penalties.apply(μ, band_width) → μ_adj
6. optimizer.solve(μ_adj, Σ, constraints) → weights
7. metrics.record(forecast, portfolio, realized_next_period)
```

## Key types

- `ForecastResult` — point forecast, quantile dict, band width, horizon, as_of
- `PortfolioWeights` — ticker → weight, turnover from prior
- `BacktestState` — rolling window cursor, holdings, PnL series

## TimesFM integration

`TimesFMAdapter` wraps:

- `ForecastConfig(use_continuous_quantile_head=True, fix_quantile_crossing=True)`
- `forecast()` for returns-only
- `forecast_with_covariates()` when XReg features are wired

Quantile output shape (per TimesFM docs): `(n_series, horizon, 10)` — mean + 10th–90th.

## Extension points

Implement in order:

1. `IndiaMarketAdapter` + `YFinanceLoader` + `FeaturePipeline`
2. `TimesFMAdapter.infer`
3. `ReturnShrinkagePenalty` + `MeanVarianceOptimizer`
4. `WalkForwardEngine.run`
5. Clone for `USMarketAdapter`
6. `StudyRunner` for A/B/C
