"""Settings & configuration page."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from dashboard.theme import GLOBAL_CSS, COLORS
from dashboard.cache import result_age, _pkl_path

st.set_page_config(page_title="Settings · TimesFM", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

st.markdown(
    "<h1 style='font-family:Fira Code,monospace;font-size:24px;'>Settings & Config</h1>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Config inspector
# ------------------------------------------------------------------
st.markdown("### Merged Configuration")
from src.utils.config import load_config

col_i, col_u = st.columns(2)
with col_i:
    st.markdown(f"<span class='market-badge badge-india'>INDIA</span>", unsafe_allow_html=True)
    with st.expander("India config", expanded=False):
        st.json(load_config("india"))
with col_u:
    st.markdown(f"<span class='market-badge badge-us'>US</span>", unsafe_allow_html=True)
    with st.expander("US config", expanded=False):
        st.json(load_config("us"))

st.divider()

# ------------------------------------------------------------------
# Cache management
# ------------------------------------------------------------------
st.markdown("### Cache Management")

col1, col2 = st.columns(2)
with col1:
    st.metric("India cache age", result_age("india"))
    if st.button("Clear India cache"):
        p = _pkl_path("india")
        if p.exists():
            p.unlink()
            st.success("India cache cleared.")
        else:
            st.info("No India cache found.")

with col2:
    st.metric("US cache age", result_age("us"))
    if st.button("Clear US cache"):
        p = _pkl_path("us")
        if p.exists():
            p.unlink()
            st.success("US cache cleared.")
        else:
            st.info("No US cache found.")

st.divider()

# ------------------------------------------------------------------
# Data directory summary
# ------------------------------------------------------------------
st.markdown("### Data Directory")

data_root = Path(__file__).resolve().parents[2] / "data"
for market in ["india", "us"]:
    price_dir = data_root / "raw" / market / "prices"
    cov_dir   = data_root / "raw" / market / "covariates"
    n_price   = len(list(price_dir.glob("*.csv"))) if price_dir.exists() else 0
    n_cov     = len(list(cov_dir.glob("*.csv")))   if cov_dir.exists() else 0
    st.markdown(
        f"**{market.upper()}** — {n_price} price CSVs · {n_cov} covariate files"
    )

st.divider()
st.caption("TimesFM Quantile Portfolio Engine · Phase 1–5 complete")
