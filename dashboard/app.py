"""
TimesFM Quantile Portfolio Engine — Dashboard entry point.

Run:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dashboard.theme import GLOBAL_CSS, COLORS
from dashboard.cache import ensure_result, result_age, run_and_cache

st.set_page_config(
    page_title="TimesFM Quant Portfolio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Sidebar — global controls
# ------------------------------------------------------------------

_c_secondary = COLORS["secondary"]
_c_india = COLORS["india"]
_c_us = COLORS["us"]

with st.sidebar:
    st.markdown(
        "<h2 style='margin-top:0;font-family:Fira Code,monospace;font-size:16px;"
        f"color:{_c_secondary};'>TimesFM · Quant Portfolio</h2>",
        unsafe_allow_html=True,
    )
    st.caption("Equity Price Forecasting with Quantile Bands")
    st.divider()

    st.markdown("**Backtest Settings**")
    start_date  = st.text_input("Start Date", "2021-01-01")
    end_date    = st.text_input("End Date",   "2024-12-31")
    step_days   = st.selectbox("Rebalance Frequency", [21, 10, 5],
                               format_func=lambda x: {21:"Monthly (21d)", 10:"Bi-weekly (10d)", 5:"Weekly (5d)"}[x])

    st.divider()
    st.markdown("**Cache Status**")
    col_i, col_u = st.columns(2)
    col_i.metric("India", result_age("india"))
    col_u.metric("US",    result_age("us"))

    st.divider()
    run_india = st.button("Run India Backtest", use_container_width=True, type="primary")
    run_us    = st.button("Run US Backtest",    use_container_width=True, type="primary")
    run_both  = st.button("Run Both Markets",   use_container_width=True)

# ------------------------------------------------------------------
# Trigger runs from sidebar buttons
# ------------------------------------------------------------------

progress = st.empty()

if run_india or run_both:
    run_and_cache("india", start=start_date, end=end_date,
                  step_days=step_days, progress_placeholder=progress)
    st.rerun()

if run_us or run_both:
    run_and_cache("us", start=start_date, end=end_date,
                  step_days=step_days, progress_placeholder=progress)
    st.rerun()

# ------------------------------------------------------------------
# Overview — load cached results
# ------------------------------------------------------------------

india = ensure_result("india")
us    = ensure_result("us")

st.markdown(
    "<h1 style='font-family:Fira Code,monospace;font-size:28px;"
    "letter-spacing:-0.03em;margin-bottom:4px;'>TimesFM Quantile Portfolio Engine</h1>",
    unsafe_allow_html=True,
)
st.caption("Walk-forward backtest · TimesFM 2.5 · US & India equities · Quantile uncertainty bands")
st.divider()

# ------------------------------------------------------------------
# Hero KPI strip
# ------------------------------------------------------------------

if india is None and us is None:
    st.info("No backtest results yet. Click **Run Both Markets** in the sidebar to start.")
    st.stop()

def _pm(result, key, pct=True, fmt=".2f"):
    v = (result or {}).get("portfolio_metrics", {}).get(key, None)
    if v is None:
        return "—"
    return f"{v*100:{fmt}}%" if pct else f"{v:{fmt}}"

def _fm(result, key, fmt=".3f"):
    v = (result or {}).get("forecast_metrics", {}).get(key, None)
    return f"{v:{fmt}}" if v is not None else "—"

c1, c2, c3, c4, c5, c6 = st.columns(6)

c1.markdown('<span class="market-badge badge-india">INDIA NSE</span>', unsafe_allow_html=True)
c1.metric("Ann. Return",  _pm(india, "ann_return"))
c2.metric("Sharpe Ratio", _pm(india, "sharpe", pct=False))
c3.metric("Sign Hit",     _fm(india, "sign_hit"))

c4.markdown('<span class="market-badge badge-us">US S&P100</span>', unsafe_allow_html=True)
c4.metric("Ann. Return",  _pm(us, "ann_return"))
c5.metric("Sharpe Ratio", _pm(us, "sharpe", pct=False))
c6.metric("Sign Hit",     _fm(us, "sign_hit"))

st.divider()

# ------------------------------------------------------------------
# Side-by-side cumulative returns preview
# ------------------------------------------------------------------

from dashboard.components.forecast_chart import cumulative_returns_chart

col_l, col_r = st.columns(2)

if india and not india["portfolio_returns"].empty:
    with col_l:
        st.markdown(
            f"<h3 style='color:{_c_india};'>India — Cumulative Returns</h3>",
            unsafe_allow_html=True
        )
        fig = cumulative_returns_chart(
            india["portfolio_returns"],
            india["benchmark_returns"],
            title="",
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

if us and not us["portfolio_returns"].empty:
    with col_r:
        st.markdown(
            f"<h3 style='color:{_c_us};'>US — Cumulative Returns</h3>",
            unsafe_allow_html=True
        )
        fig = cumulative_returns_chart(
            us["portfolio_returns"],
            us["benchmark_returns"],
            title="",
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------
# Quick comparison table
# ------------------------------------------------------------------

import pandas as pd

st.divider()
st.markdown("### Quick Comparison — TimesFM-MV Portfolio")

rows = []
for market, result in [("India 🟠", india), ("US 🔵", us)]:
    if result is None:
        continue
    pm = result.get("portfolio_metrics", {})
    fm = result.get("forecast_metrics", {})
    qm = result.get("quantile_metrics", {})
    rows.append({
        "Market":        market,
        "Ann. Return":   f"{pm.get('ann_return', 0)*100:+.1f}%",
        "Sharpe":        f"{pm.get('sharpe', 0):.2f}",
        "Max Drawdown":  f"{pm.get('max_drawdown', 0)*100:.2f}%",
        "Sign Hit":      f"{fm.get('sign_hit', 0):.3f}",
        "80% Coverage":  f"{qm.get('coverage_80', 0):.3f}",
        "Avg Band":      f"{qm.get('avg_band_80', 0)*100:.2f}%",
        "Steps":         fm.get("n_forecasts", "—"),
    })

if rows:
    st.dataframe(pd.DataFrame(rows).set_index("Market"), use_container_width=True)

st.markdown(
    '<p class="caption-text">Navigate to India Analysis, US Analysis, or Cross-Market Compare using the sidebar pages.</p>',
    unsafe_allow_html=True,
)
