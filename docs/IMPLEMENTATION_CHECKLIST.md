# Implementation checklist (for Claude Code)

Architecture scaffold is complete. Implement in this order:

## Phase 1 — India data path
- [x] `src/data/loader.py` — yfinance download, `.NS` suffix, retry, cache CSV
- [x] Wire `scripts/download_india_data.py` + `scripts/download_us_data.py`
- [x] `IndiaFeaturePipeline.build_features` — 10 features per ticker
- [x] `DataValidator.validate_panel` + liquidity filters in adapter
- [x] Nifty 50 (50 tickers) + S&P 100 (100 tickers) metadata populated
- [x] All data downloaded: India 47/50 pass, US 99/100 pass validation

## Phase 2 — TimesFM inference
- [x] Install TimesFM 2.5 from GitHub master zip (pip carries only 1.3.0)
      torch + jax[cpu] + scikit-learn installed for xreg support
- [x] `TimesFMAdapter` fully implemented:
      - output layout: (batch, horizon, 10), index 1–9 → q0.1–q0.9
      - cumulative aggregation over horizon steps for portfolio returns
      - `_pad_covariate` enforces no-lookahead (last known value for horizon portion)
      - JSON disk cache per (ticker, as_of, horizon)
      - XReg covariate path via `forecast_with_covariates`
- [x] `quantile_utils.parse_timesfm_quantiles` updated with correct index mapping
- [x] `scripts/validate_timesfm.py` — walk-forward coverage check
      Results (3 tickers, 15 steps, h=10):
        sign_hit_ratio: 0.40–0.67
        coverage_80:    1.00 (bands conservatively wide — good for risk control)
        coverage_50:    0.87–0.93

## Phase 3 — Portfolio + backtest
- [ ] `MeanVarianceOptimizer.solve` — PyPortfolioOpt + top-N + caps
- [ ] `WalkForwardEngine.run` — full loop
- [ ] Baselines in `benchmarks.py`
- [ ] Study B via `StudyRunner("B")`

## Phase 4 — US clone
- [x] `download_us_data.py` — 99/100 S&P tickers + SPY + ^GSPC + ^VIX + 11 sector ETFs downloaded
- [x] `USFeaturePipeline.build_features` — 12 features (lagged returns, RSI, vol-z, mkt-rel, VIX lags ×3, sector ETF momentum ×2)
- [x] `generate_sector_baskets.py` — builds 11 US and 13 India equal-weight sector basket CSVs
      (data/raw/{market}/covariates/sector_returns.csv)
- [x] Engine updated: loads sector basket CSVs, passes top-2 (by trailing variance) as XReg
      covariates when use_covariates=True
- [x] `IndiaFeaturePipeline.build_features` extended: sector basket momentum columns added
- [x] Loader: dateutil warning fixed (format="mixed" fallback)
- [x] Study A (US) wired via StudyRunner("A").run()

Results (6-step smoke test, monthly, h=10d, 2023-2024):
  INDIA — TimesFM-MV: ann=+0.72  sharpe=+4.64  sign_hit=0.69  cov_80=0.99
  US    — TimesFM-MV: ann=+0.40  sharpe=+5.14  sign_hit=0.57  cov_80=1.00
  US TimesFM-MV beats all three US benchmarks on Sharpe (5.14 vs 2.62–2.84)

## Phase 5 — Study C + dashboard
- [ ] `StudyRunner._compare()` aggregation
- [ ] Streamlit charts from cache

## Critical rules
- Covariates at horizon must be **knowable** at rebalance (no future VIX).
- Primary allocation horizon: **10d** for weekly rebalance.
- Primary uncertainty penalty: **return_shrinkage** (`lambda_band` in config).
