# Research question & hypotheses

## Question

Can TimesFM-based short-horizon return forecasts with quantile uncertainty bands improve portfolio construction and risk control in US and Indian equity markets versus simple benchmark allocations?

## Horizons & context

- Forecast horizons: **5, 10, 21** trading days (primary allocation: **10** for weekly rebalance).
- Context: **252** trading days per inference window.
- Rebalance: **weekly** (Friday).

## Hypotheses

1. **H1 (risk control):** Penalizing wide quantile bands reduces max drawdown vs unpenalized mean-variance at similar turnover.
2. **H2 (covariates):** XReg covariates (VIX, sector momentum, market-relative strength) improve MAE and sign hit ratio vs returns-only TimesFM.
3. **H3 (markets):** India exhibits wider bands and higher turnover sensitivity; US shows tighter quantile calibration.

## Evaluation layers

### Layer 1 — Forecast quality

- MAE, RMSE, sign hit ratio on log returns.

### Layer 2 — Uncertainty quality

- Empirical coverage (10–90%, 25–75% bands).
- Average band width; calibration by horizon and regime (VIX terciles).

### Layer 3 — Portfolio outcomes

- Annualized return, volatility, Sharpe, max drawdown, turnover.
- Benchmark-relative alpha / information ratio.

## Baselines

| Market | Baselines |
|--------|-----------|
| US | Historical mean, momentum rank, equal-weight liquid basket |
| India | Nifty 50 buy-and-hold, rules-based momentum top-N |
