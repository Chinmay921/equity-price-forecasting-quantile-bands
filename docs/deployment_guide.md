# Deployment guide (draft)

## Local development

1. Python 3.10+
2. `pip install -e ".[dev]"`
3. Install TimesFM from [google-research/timesfm](https://github.com/google-research/timesfm) with `[torch,xreg]`
4. Run `scripts/check_timesfm_system.py` for RAM/GPU checks

## Data directories

Create on first run (gitignored):

```
data/raw/{india,us}/prices/
data/raw/{india,us}/covariates/
data/processed/{india,us}/features/
data/cache/
```

## Streamlit dashboard

```bash
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```

## Production notes (future)

- Cache quantile forecasts under `data/cache/` keyed by `(market, as_of, horizon, ticker)`.
- Batch inference via `src/utils/parallel.py`.
- Pin TimesFM model revision and config hashes in experiment YAML.
