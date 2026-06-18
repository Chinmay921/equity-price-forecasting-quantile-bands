# TimesFM Quantile Portfolio Engine

> **Can TimesFM-based short-horizon return forecasts with quantile uncertainty bands improve portfolio construction and risk control in US and Indian equity markets versus simple benchmark allocations?**

A walk-forward portfolio backtesting system built on **TimesFM 2.5** (Google DeepMind's 200M-parameter time-series foundation model). Uses continuous quantile forecasting to size uncertainty penalties in a mean-variance optimizer — tested across two structurally different equity markets (Nifty 50 and S&P 100) with a cross-market Study C comparison.

---

## Results at a Glance

| Study | Market | Universe | Steps | Ann. Return | Sharpe | Sign Hit | 80% Coverage |
|-------|--------|----------|-------|-------------|--------|----------|--------------|
| **B** | India (NSE) | Nifty 50 · 47 tickers | 37 | **+40.2%** | **2.22** | 0.568 | 0.991 |
| **A** | US (S&P 100) | S&P 100 · 99 tickers | 36 | **+4.5%** | **0.43** | 0.529 | 0.994 |

*Monthly rebalance, 2021–2024, horizon = 10 trading days. All benchmarks run on the same walk-forward windows.*

**India benchmark comparison (Sharpe):** TimesFM-MV 2.22 vs Equal-weight 1.55 vs Buy-and-hold 0.64 vs Momentum 2.44

**US benchmark comparison (Sharpe):** TimesFM-MV 0.43 vs Equal-weight 0.49 vs Buy-and-hold 0.43 vs Momentum 0.18

**Key finding:** TimesFM 2.5 provides consistent directional signal (>50% sign hit in both markets) with conservatively wide uncertainty bands (80% empirical coverage ≈ 0.99), which translates to effective drawdown control through the return-shrinkage penalty.

---

## Dashboard Preview

```
streamlit run dashboard/app.py
```

Four pages: **Overview** · **India Analysis** · **US Analysis** · **Study C Cross-Market**

Features: cumulative return charts, quantile fan charts (per ticker), weights heatmap over time, band-width histograms, per-ticker coverage tables, performance radar, and a written research answer.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Market Adapters                                  │
│          IndiaMarketAdapter          USMarketAdapter                    │
│   universe · benchmark · covariates · liquidity · sector mapping        │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                      Data Pipeline                                      │
│   YFinanceLoader → DataValidator → FeaturePipeline                      │
│   log returns · lagged returns · RSI · volume-z · market-relative       │
│   VIX lags (US) · sector basket momentum · Nifty-relative (India)       │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                     TimesFM 2.5  (200M params)                          │
│   context: 252-day log-return series per ticker                         │
│   output: point forecast + q0.1/q0.25/q0.5/q0.75/q0.9 per step         │
│   optional XReg covariates: benchmark returns + VIX + top-2 sectors     │
│   aggregation: cumulative sum over horizon (10d / 5d / 21d)             │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                   Uncertainty Penalty                                   │
│   μ_adj = μ − λ × (q90 − q10)   [return shrinkage]                     │
│   or: Σ_ii += γ × band_width²   [covariance diagonal inflation]         │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│                 Mean-Variance Optimizer (PyPortfolioOpt)                 │
│   Top-N pre-selection → max_sharpe → turnover soft-cap → clean_weights  │
│   Ledoit-Wolf–style shrinkage · long-only · per-market weight caps      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────────┐
│               Walk-Forward Backtest Engine                              │
│   WalkForwardWalker · Rebalancer (transaction costs) · benchmarks       │
│   forecast metrics · quantile coverage · portfolio performance          │
│   Study A (US) / Study B (India) / Study C (cross-market)              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
.
├── config/
│   ├── base.yaml              # shared: horizons, quantiles, TimesFM params
│   ├── india.yaml             # Nifty universe, ^NSEI benchmark, INR filters
│   ├── us.yaml                # S&P 100, SPY/^GSPC benchmark, sector ETFs
│   └── portfolio.yaml         # optimizer method, uncertainty penalty, constraints
│
├── data/
│   ├── raw/{india,us}/
│   │   ├── prices/            # per-ticker OHLCV CSVs (yfinance)
│   │   ├── covariates/        # sector_returns.csv per market
│   │   └── metadata/          # constituents JSON + sector mapping
│   └── cache/{india,us}/      # forecast JSON cache + backtest_result.pkl
│
├── src/
│   ├── market_adapters/       # BaseMarketAdapter, IndiaMarketAdapter, USMarketAdapter
│   ├── data/
│   │   ├── loader.py          # YFinanceLoader: batch download, retry, CSV cache
│   │   ├── validator.py       # DataValidator: missing-pct, history-length, ffill
│   │   ├── features.py        # FeaturePipeline: lagged returns, RSI, volume-z, mkt-rel
│   │   ├── india_features.py  # + Nifty-relative strength, high-beta sector flag
│   │   └── us_features.py     # + VIX lags, sector ETF momentum
│   ├── models/
│   │   ├── timesfm_adapter.py # TimesFMAdapter: load, infer, XReg, JSON cache
│   │   └── quantile_utils.py  # band_width, empirical_coverage, fix_crossing
│   ├── portfolio/
│   │   ├── optimizer.py       # MeanVarianceOptimizer (PyPortfolioOpt)
│   │   ├── uncertainty_penalties.py  # ReturnShrinkage, CovDiagonalInflation
│   │   ├── constraints.py     # PortfolioConstraints (top-N, max-weight, turnover)
│   │   ├── rebalancer.py      # turnover calc, transaction cost deduction
│   │   └── performance.py     # Sharpe, max drawdown, information ratio
│   ├── backtest/
│   │   ├── engine.py          # WalkForwardEngine.run() — main backtest loop
│   │   ├── walker.py          # WalkForwardWalker: sliding context windows
│   │   ├── benchmarks.py      # EqualWeight, BuyAndHold, MomentumTopN
│   │   └── metrics.py         # MAE, RMSE, sign_hit, quantile_metrics
│   ├── evaluation/
│   │   └── study_runner.py    # StudyRunner A/B/C → StudyResult
│   └── types.py               # ForecastResult, ForecastBatch, PortfolioWeights, StudyResult
│
├── dashboard/
│   ├── app.py                 # Streamlit entry point — overview + sidebar controls
│   ├── theme.py               # OLED dark design tokens + Plotly theme helper
│   ├── cache.py               # Pickle-based result persistence for instant loads
│   ├── components/
│   │   └── forecast_chart.py  # 7 Plotly chart functions (fan, radar, heatmap…)
│   └── pages/
│       ├── 1_India_Analysis.py
│       ├── 2_US_Analysis.py
│       ├── 3_Cross_Market_Compare.py  # Study C written findings
│       └── 4_Settings.py
│
├── scripts/
│   ├── download_india_data.py  # yfinance bulk download — Nifty 50 + covariates
│   ├── download_us_data.py     # yfinance bulk download — S&P 100 + sector ETFs
│   ├── generate_sector_baskets.py  # equal-weight sector basket return CSVs
│   └── validate_timesfm.py     # walk-forward coverage/MAE report for any tickers
│
└── tests/                      # pytest suite (9 tests)
```

---

## Installation

**Python 3.10+** required.

```bash
git clone https://github.com/<your-username>/equity-price-forecasting-quantile-bands.git
cd equity-price-forecasting-quantile-bands

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Install TimesFM 2.5

TimesFM 2.5 is not on PyPI yet — install from the Google Research GitHub:

```bash
# Download without git-lfs (avoids the LFS checkout hang)
curl -L https://github.com/google-research/timesfm/archive/refs/heads/master.zip -o /tmp/timesfm.zip
unzip /tmp/timesfm.zip -d /tmp/
pip install /tmp/timesfm-master          # base package (no cuda dependency)

# Additional dependencies for torch backend + XReg covariates
pip install torch jax scikit-learn       # CPU-only; for GPU: pip install torch --index-url https://download.pytorch.org/whl/cu121
```

> **Note:** Model weights (~800 MB) download from HuggingFace on first inference call (`google/timesfm-2.5-200m-pytorch`). Set `HF_TOKEN` for higher rate limits.

---

## Quick Start

### 1. Download market data

```bash
# India — Nifty 50 universe + ^NSEI + ^VIX (2018–2025)
python scripts/download_india_data.py --start 2018-01-01 --end 2025-01-01

# US — S&P 100 universe + SPY + ^GSPC + ^VIX + 11 sector ETFs (2018–2025)
python scripts/download_us_data.py --start 2018-01-01 --end 2025-01-01

# Build sector basket return CSVs (used as XReg covariates)
python scripts/generate_sector_baskets.py --market both
```

### 2. Validate TimesFM inference

```bash
# Quick coverage check on 3 India tickers (no covariates = faster)
python scripts/validate_timesfm.py \
    --tickers RELIANCE.NS TCS.NS HDFCBANK.NS \
    --horizon 10 --walk-steps 15 --no-covariates
```

Expected output:
```
  RELIANCE.NS → MAE=0.037 | sign_hit=0.400 | cov_80=1.000 | cov_50=0.933
  TCS.NS      → MAE=0.028 | sign_hit=0.600 | cov_80=1.000 | cov_50=0.933
  HDFCBANK.NS → MAE=0.033 | sign_hit=0.667 | cov_80=1.000 | cov_50=0.867
```

### 3. Run the backtest

```bash
# Study B — India (monthly rebalance, 2021–2024, ~35 min)
python -m src.cli backtest --market india

# Study A — US (monthly rebalance, 2021–2024, ~15 min)
python -m src.cli backtest --market us

# Or use StudyRunner directly for full control
python - <<'EOF'
from src.evaluation.study_runner import StudyRunner
result = StudyRunner("B").run(start="2021-01-01", end="2024-12-31", step_days=21)
print(result.portfolio_metrics)
EOF
```

### 4. Launch the dashboard

```bash
streamlit run dashboard/app.py
# → http://localhost:8501
```

The dashboard auto-loads cached results from `data/cache/`. Use the sidebar **Run India/US Backtest** buttons to trigger fresh runs from the UI.

---

## Configuration

Layered YAML merge order: `base.yaml` → `{india,us}.yaml` → `portfolio.yaml`

### Key parameters

| Config key | Default | Description |
|---|---|---|
| `forecast.primary_horizon` | `10` | Trading days for portfolio allocation |
| `forecast.context_length` | `252` | Historical days fed to TimesFM per step |
| `forecast.quantiles` | `[0.1, 0.25, 0.5, 0.75, 0.9]` | Output quantile levels |
| `uncertainty.penalty_mode` | `return_shrinkage` | How band width penalises expected return |
| `uncertainty.lambda_band` | `0.5` | Shrinkage strength: μ_adj = μ − λ × BW |
| `optimizer.method` | `max_sharpe` | PyPortfolioOpt objective |
| `constraints.top_n` | `20` (US) / `15` (India) | Pre-selection count before optimisation |
| `constraints.max_weight` | `0.10` (US) / `0.08` (India) | Per-position weight cap |
| `backtest.transaction_cost_bps` | `10` (US) / `15` (India) | Round-trip cost in basis points |

---

## How the uncertainty penalty works

TimesFM outputs a **full quantile distribution** for each ticker at each rebalance step. We aggregate over the forecast horizon (sum of per-day quantile values = cumulative band) then penalise expected returns:

```
μ_adj[i] = μ[i]  −  λ × (q90[i] − q10[i])
```

Assets with wider uncertainty bands (high forecast disagreement) get their expected return shrunk more aggressively before entering the optimizer. This makes the portfolio naturally underweight high-uncertainty names without needing an explicit risk model update.

---

## Feature engineering

| Feature | India | US |
|---|---|---|
| Lagged log returns (1/5/10/21d) | ✓ | ✓ |
| RSI (14d) | ✓ | ✓ |
| Volume z-score (20d) | ✓ | ✓ |
| Market-relative strength (20d) | ✓ | ✓ |
| Nifty-relative strength (20d) | ✓ | — |
| High-beta sector flag | ✓ | — |
| Sector basket momentum (5d/20d) | ✓ | — |
| VIX lags (1/5/10d) | — | ✓ |
| Sector ETF momentum (5d/20d, 11 ETFs) | — | ✓ |

**Note:** Features feed the XReg covariate path in TimesFM. The base context input is always raw log returns — TimesFM is a foundation model and doesn't require features for its primary inference.

---

## Studies

| Study | Description | Entry point |
|-------|-------------|-------------|
| **Study A** | US-only — S&P 100 universe, SPY benchmark, sector ETF covariates | `StudyRunner("A").run()` |
| **Study B** | India-only — Nifty 50 universe, ^NSEI benchmark, sector basket covariates | `StudyRunner("B").run()` |
| **Study C** | Cross-market — aggregates A + B, compares forecast quality and portfolio performance | `StudyRunner("C").run()` |

Study C compares three evaluation layers:
1. **Forecast quality** — MAE, RMSE, sign hit ratio
2. **Uncertainty calibration** — empirical coverage at 80% and 50% intervals
3. **Portfolio outcomes** — annualised return, Sharpe, max drawdown, information ratio vs benchmarks

---

## Running Tests

```bash
pytest tests/ -v
```

```
tests/test_features.py          3 passed
tests/test_backtest_engine.py   2 passed
tests/test_optimizer.py         1 passed
tests/test_timesfm_adapter.py   3 passed
```

---

## Design Decisions

**Why TimesFM 2.5?**
The 2.5 release added a continuous quantile head (`use_continuous_quantile_head=True`) that prevents quantile collapse at longer horizons and supports XReg covariates via `forecast_with_covariates`. This makes it the only zero-shot foundation model with native quantile output suitable for portfolio uncertainty quantification.

**Why cumulative aggregation over the horizon?**
TimesFM outputs per-step forecasts. Summing log-return forecasts across the horizon gives the cumulative return estimate — what a rebalancing optimizer actually needs. Summing quantile values across steps gives a conservative (wider) band, which is appropriate for risk-averse portfolio construction.

**Why return shrinkage over covariance inflation?**
Return shrinkage (`λ × BW`) is transparent, tunable with a single scalar, and directly interpretable: an asset with a 30% band gets its expected return reduced by 15% (at λ = 0.5). Covariance diagonal inflation has similar effect but is harder to reason about and interacts with the Ledoit-Wolf shrinkage already applied to the sample covariance.

**Why no fine-tuning?**
TimesFM 2.5 is used in zero-shot rolling inference mode. Fine-tuning the 200M-parameter model on each rebalance window would be computationally prohibitive and risks overfitting the quantile head to market regimes. The XReg covariate path (linear regression on residuals) provides market-specific adaptation without gradient updates.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `timesfm` (GitHub master) | Foundation model inference |
| `torch` | PyTorch backend for TimesFM |
| `jax`, `scikit-learn` | XReg covariate path |
| `yfinance` | OHLCV data download |
| `PyPortfolioOpt` | Mean-variance optimisation |
| `pandas`, `numpy` | Data manipulation |
| `streamlit` | Dashboard |
| `plotly` | Interactive charts |
| `structlog` | Structured logging |
| `pyyaml` | Config loading |
| `pyarrow` | Parquet support |
| `pytest` | Test suite |

---

## Limitations & Future Work

- **Survivorship bias:** Constituent lists are point-in-time (Jan 2025). Use historical index membership for production-grade backtests.
- **Transaction cost model:** Flat BPS model; realistic impact varies with trade size and liquidity.
- **XReg covariates for horizon:** Covariate arrays for the horizon portion use last-known values (no lookahead). Future work could use forecasted covariate values.
- **No intraday or alternative data:** The pipeline is daily OHLCV only.
- **TimesFM fine-tuning:** The XReg path provides light adaptation; full PEFT fine-tuning on market-specific data could improve sign hit ratios.
- **Multi-horizon blending:** Currently uses only the primary horizon (10d) for allocation; blending 5d/10d/21d forecasts via a meta-optimizer is left as an extension.

---

## Repository

```
Author  : Chinmay Dongarkar
Context : MSc Business Analytics — Quantitative Finance project
Model   : TimesFM 2.5 (Google DeepMind / google-research/timesfm)
Markets : India NSE (Nifty 50) · US NYSE/NASDAQ (S&P 100)
Period  : 2021–2024 walk-forward backtest
```

---

## License

MIT — see [LICENSE](LICENSE) for details.

Model weights are subject to the [TimesFM Apache 2.0 license](https://github.com/google-research/timesfm/blob/master/LICENSE).
Market data sourced from Yahoo Finance via `yfinance` for research purposes.
