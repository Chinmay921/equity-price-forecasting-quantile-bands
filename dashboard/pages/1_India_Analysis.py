"""India (NSE) deep-dive analysis page."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard.theme import GLOBAL_CSS, COLORS
from dashboard.cache import ensure_result
from dashboard.components.forecast_chart import (
    cumulative_returns_chart,
    quantile_fan_chart,
    weights_heatmap,
    band_width_histogram,
)

st.set_page_config(page_title="India Analysis · TimesFM", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

st.markdown(
    f"<h1 style='font-family:Fira Code,monospace;font-size:24px;color:{COLORS['india']};'>"
    "India NSE — Deep-Dive Analysis</h1>",
    unsafe_allow_html=True,
)
st.caption("Nifty 50 universe · TimesFM-MV strategy vs benchmarks · Quantile band validation")

result = ensure_result("india")

if result is None:
    st.warning("No India backtest cached yet. Go to the **Overview** page and click **Run India Backtest**.")
    st.stop()

pm  = result.get("portfolio_metrics", {})
fm  = result.get("forecast_metrics", {})
qm  = result.get("quantile_metrics", {})
bm  = result.get("benchmark_metrics", {})
wr  = result.get("portfolio_returns", pd.Series(dtype=float))
fdf = result.get("forecast_records", pd.DataFrame())
wh  = result.get("weights_history", {})
bmr = result.get("benchmark_returns", {})

# ------------------------------------------------------------------
# KPI strip
# ------------------------------------------------------------------

st.divider()
c1, c2, c3, c4, c5, c6 = st.columns(6)

def _v(d, k, pct=True):
    v = d.get(k, 0) or 0
    return f"{v*100:+.2f}%" if pct else f"{v:.3f}"

c1.metric("Ann. Return",    _v(pm, "ann_return"),       help="Annualised portfolio return")
c2.metric("Sharpe Ratio",   _v(pm, "sharpe", pct=False), help="Sharpe ratio (risk-free = 4%)")
c3.metric("Max Drawdown",   _v(pm, "max_drawdown"),      help="Maximum peak-to-trough drawdown")
c4.metric("Sign Hit Ratio", _v(fm, "sign_hit", pct=False), help="Fraction of correct directional forecasts")
c5.metric("80% Coverage",   _v(qm, "coverage_80", pct=False), help="Empirical fraction of realized returns inside q10–q90")
c6.metric("Avg Band Width", f"{(qm.get('avg_band_80', 0) or 0)*100:.2f}%", help="Average q90−q10 uncertainty band width")

st.divider()

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------

tab_perf, tab_fcast, tab_weights, tab_raw = st.tabs([
    "Portfolio Performance", "Forecast Quality", "Holdings", "Raw Data"
])

# ---- Tab 1: Performance ----
with tab_perf:
    col_main, col_bm = st.columns([2, 1])

    with col_main:
        if not wr.empty:
            fig = cumulative_returns_chart(wr, bmr, title="Cumulative Returns — India")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No portfolio return data available.")

    with col_bm:
        st.markdown("**Benchmark Comparison**")
        bm_rows = [{"Strategy": "TimesFM-MV", **{
            "Ann Return": f"{pm.get('ann_return',0)*100:+.1f}%",
            "Sharpe":     f"{pm.get('sharpe',0):.2f}",
            "Max DD":     f"{pm.get('max_drawdown',0)*100:.2f}%",
        }}]
        for name, mets in bm.items():
            bm_rows.append({
                "Strategy": name.replace("_", " ").title(),
                "Ann Return": f"{mets.get('ann_return',0)*100:+.1f}%",
                "Sharpe":     f"{mets.get('sharpe',0):.2f}",
                "Max DD":     f"{mets.get('max_drawdown',0)*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(bm_rows).set_index("Strategy"), use_container_width=True)

        st.markdown("**Forecast Statistics**")
        st.json({
            "MAE":         round(fm.get("mae", 0) or 0, 5),
            "RMSE":        round(fm.get("rmse", 0) or 0, 5),
            "Sign Hit":    round(fm.get("sign_hit", 0) or 0, 3),
            "N Forecasts": fm.get("n_forecasts", 0),
        })

# ---- Tab 2: Forecast Quality ----
with tab_fcast:
    if fdf.empty:
        st.info("No forecast records in cache.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            bw_fig = band_width_histogram(fdf, "india")
            st.plotly_chart(bw_fig, use_container_width=True, config={"displayModeBar": False})

        with col_b:
            # Ticker selector for fan chart
            tickers = sorted(fdf["ticker"].unique().tolist())
            selected = st.selectbox("Select ticker for fan chart", tickers)
            fan = quantile_fan_chart(fdf, selected)
            if fan:
                st.plotly_chart(fan, use_container_width=True, config={"displayModeBar": False})

        # Per-ticker coverage table
        st.markdown("**Per-Ticker Coverage (80% Interval)**")
        if "q10" in fdf.columns and "q90" in fdf.columns:
            cov_rows = []
            for t, grp in fdf.groupby("ticker"):
                inside = ((grp["realized"] >= grp["q10"]) & (grp["realized"] <= grp["q90"])).mean()
                cov_rows.append({
                    "Ticker": t.replace(".NS", ""),
                    "Coverage": f"{inside:.3f}",
                    "Avg BW": f"{grp['band_width'].mean()*100:.2f}%",
                    "Sign Hit": f"{(grp['point'].apply(lambda x: 1 if x>0 else -1) == grp['realized'].apply(lambda x: 1 if x>0 else -1)).mean():.3f}",
                    "N Steps": len(grp),
                })
            cov_df = pd.DataFrame(cov_rows).set_index("Ticker")
            st.dataframe(cov_df, use_container_width=True)

# ---- Tab 3: Holdings ----
with tab_weights:
    if wh:
        hm = weights_heatmap(wh, top_n=15)
        if hm:
            st.plotly_chart(hm, use_container_width=True, config={"displayModeBar": False})

        # Most recent weights table
        latest_date = sorted(wh.keys())[-1]
        latest_w = wh[latest_date]
        st.markdown(f"**Latest Holdings — {latest_date}**")
        w_df = (
            pd.DataFrame.from_dict(latest_w, orient="index", columns=["Weight"])
            .sort_values("Weight", ascending=False)
        )
        w_df["Weight"] = w_df["Weight"].map(lambda x: f"{x*100:.2f}%")
        w_df.index = [t.replace(".NS", "") for t in w_df.index]
        st.dataframe(w_df, use_container_width=True)
    else:
        st.info("No weight history available.")

# ---- Tab 4: Raw Data ----
with tab_raw:
    st.markdown("**Forecast Records**")
    if not fdf.empty:
        display_cols = [c for c in ["as_of","ticker","point","realized","band_width","q10","q90"] if c in fdf.columns]
        st.dataframe(
            fdf[display_cols].sort_values(["as_of","ticker"]).reset_index(drop=True),
            use_container_width=True,
        )
        csv = fdf.to_csv(index=False).encode()
        st.download_button("Download Forecast Records (CSV)", csv,
                           "india_forecasts.csv", "text/csv")
    else:
        st.info("No records available.")

    st.markdown("**Portfolio Returns**")
    if not wr.empty:
        st.dataframe(
            wr.reset_index().rename(columns={"index":"date","return":"portfolio_return"}),
            use_container_width=True,
        )
