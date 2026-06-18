"""Reusable Plotly chart components for the dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.theme import COLORS, CHART_COLORS, apply_plotly_theme


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Convert a '#RRGGBB' hex string to 'rgba(r,g,b,alpha)' for Plotly."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ------------------------------------------------------------------
# Cumulative returns fan chart (portfolio vs benchmarks)
# ------------------------------------------------------------------

def cumulative_returns_chart(
    portfolio: pd.Series,
    benchmarks: dict[str, pd.Series],
    title: str = "Cumulative Portfolio Returns",
    height: int = 380,
) -> go.Figure:
    """Line chart of cumulative log-returns for strategy + benchmarks."""
    fig = go.Figure()

    def _cum(s: pd.Series) -> pd.Series:
        return (1 + s).cumprod() - 1

    bm_colors = {
        "equal_weight":          CHART_COLORS["equal_wt"],
        "momentum_top_n":        CHART_COLORS["momentum"],
        "buy_and_hold_benchmark": CHART_COLORS["buy_hold"],
    }

    for name, series in benchmarks.items():
        if series.empty:
            continue
        aligned = series.reindex(portfolio.index).fillna(0)
        fig.add_trace(go.Scatter(
            x=aligned.index,
            y=_cum(aligned).values * 100,
            mode="lines",
            name=name.replace("_", " ").title(),
            line=dict(color=bm_colors.get(name, COLORS["muted"]), width=1.5, dash="dot"),
            opacity=0.7,
        ))

    # Portfolio on top — solid, primary color
    fig.add_trace(go.Scatter(
        x=portfolio.index,
        y=_cum(portfolio).values * 100,
        mode="lines",
        name="TimesFM-MV",
        line=dict(color=CHART_COLORS["portfolio"], width=2.5),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.05)",
    ))

    fig.update_yaxes(ticksuffix="%")
    apply_plotly_theme(fig, title=title, height=height)
    return fig


# ------------------------------------------------------------------
# Quantile forecast fan chart (one ticker, one as_of)
# ------------------------------------------------------------------

def quantile_fan_chart(
    forecast_records: pd.DataFrame,
    ticker: str,
    title: str = "",
    height: int = 360,
) -> go.Figure | None:
    """Forecast vs realized with q10/q90 confidence band for one ticker."""
    df = forecast_records[forecast_records["ticker"] == ticker].copy()
    if df.empty:
        return None
    df = df.sort_values("as_of")

    fig = go.Figure()

    has_bands = "q10" in df.columns and "q90" in df.columns

    if has_bands:
        fig.add_trace(go.Scatter(
            x=pd.concat([df["as_of"], df["as_of"].iloc[::-1]]),
            y=pd.concat([df["q90"] * 100, df["q10"].iloc[::-1] * 100]),
            fill="toself",
            fillcolor=CHART_COLORS["band_fill"],
            line=dict(color=CHART_COLORS["band_edge"], width=0.5),
            name="80% Interval (q10–q90)",
            hoverinfo="skip",
        ))

    fig.add_trace(go.Scatter(
        x=df["as_of"], y=df["point"] * 100,
        mode="lines+markers",
        name="Point Forecast",
        line=dict(color=CHART_COLORS["portfolio"], width=2, dash="dash"),
        marker=dict(size=5),
    ))

    fig.add_trace(go.Scatter(
        x=df["as_of"], y=df["realized"] * 100,
        mode="lines+markers",
        name="Realized Return",
        line=dict(color=COLORS["positive"], width=2),
        marker=dict(size=5, symbol="diamond"),
    ))

    fig.add_hline(y=0, line=dict(color=COLORS["border"], width=1, dash="dot"))
    fig.update_yaxes(ticksuffix="%")
    apply_plotly_theme(fig, title=title or f"Forecast vs Realized — {ticker}", height=height)
    return fig


# ------------------------------------------------------------------
# Forecast quality bar chart
# ------------------------------------------------------------------

def forecast_quality_chart(
    metrics_india: dict,
    metrics_us: dict,
    height: int = 300,
) -> go.Figure:
    """Grouped bar comparing forecast quality across markets."""
    keys   = ["mae", "rmse", "sign_hit"]
    labels = ["MAE", "RMSE", "Sign Hit Ratio"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="India",
        x=labels,
        y=[metrics_india.get(k, 0) for k in keys],
        marker_color=COLORS["india"],
        text=[f"{metrics_india.get(k, 0):.3f}" for k in keys],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="US",
        x=labels,
        y=[metrics_us.get(k, 0) for k in keys],
        marker_color=COLORS["us"],
        text=[f"{metrics_us.get(k, 0):.3f}" for k in keys],
        textposition="outside",
    ))

    fig.update_layout(barmode="group")
    apply_plotly_theme(fig, title="Forecast Quality: India vs US", height=height)
    return fig


# ------------------------------------------------------------------
# Portfolio metrics radar / spider
# ------------------------------------------------------------------

def metrics_radar_chart(
    metrics_india: dict,
    metrics_us: dict,
    height: int = 360,
) -> go.Figure:
    """Radar chart of normalised portfolio metrics for cross-market comparison."""
    cats = ["Ann Return", "Sharpe", "Sign Hit", "Cov 80%", "Low DrawDown"]

    def _safe(d, key, scale=1.0):
        v = d.get(key, 0) or 0
        return float(v) * scale

    # Normalise each metric to [0,1] roughly for radar display
    india_vals = [
        min(1, max(0, _safe(metrics_india["portfolio"], "ann_return") / 2)),
        min(1, max(0, _safe(metrics_india["portfolio"], "sharpe") / 10)),
        _safe(metrics_india["forecast"], "sign_hit"),
        _safe(metrics_india["quantile"], "coverage_80"),
        min(1, max(0, 1 + _safe(metrics_india["portfolio"], "max_drawdown"))),
    ]
    us_vals = [
        min(1, max(0, _safe(metrics_us["portfolio"], "ann_return") / 2)),
        min(1, max(0, _safe(metrics_us["portfolio"], "sharpe") / 10)),
        _safe(metrics_us["forecast"], "sign_hit"),
        _safe(metrics_us["quantile"], "coverage_80"),
        min(1, max(0, 1 + _safe(metrics_us["portfolio"], "max_drawdown"))),
    ]

    fig = go.Figure()
    for vals, name, color in [
        (india_vals, "India", COLORS["india"]),
        (us_vals, "US", COLORS["us"]),
    ]:
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            fillcolor=_hex_to_rgba(color, 0.12),
            line=dict(color=color, width=2),
            name=name,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor=COLORS["surface"],
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor=COLORS["border"],
                tickfont=dict(size=9, color=COLORS["muted"]),
            ),
            angularaxis=dict(
                gridcolor=COLORS["border"],
                tickfont=dict(size=11, color=COLORS["text"]),
            ),
        )
    )
    apply_plotly_theme(fig, title="Cross-Market Performance Radar", height=height)
    return fig


# ------------------------------------------------------------------
# Quantile coverage bar
# ------------------------------------------------------------------

def coverage_bar_chart(
    quantile_metrics_india: dict,
    quantile_metrics_us: dict,
    height: int = 260,
) -> go.Figure:
    """Bar chart comparing empirical coverage vs theoretical targets."""
    markets = ["India", "US"]
    cov80 = [
        quantile_metrics_india.get("coverage_80", 0),
        quantile_metrics_us.get("coverage_80", 0),
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Empirical Coverage (80% interval)",
        x=markets,
        y=[v * 100 for v in cov80],
        marker_color=[COLORS["india"], COLORS["us"]],
        text=[f"{v * 100:.1f}%" for v in cov80],
        textposition="outside",
    ))
    fig.add_hline(
        y=80, line=dict(color=COLORS["accent"], dash="dash", width=1.5),
        annotation_text="Target 80%",
        annotation_font=dict(color=COLORS["accent"], size=11),
    )
    fig.update_yaxes(range=[0, 115], ticksuffix="%")
    apply_plotly_theme(fig, title="Quantile Band Coverage", height=height)
    return fig


# ------------------------------------------------------------------
# Weights heatmap (top holdings over time)
# ------------------------------------------------------------------

def weights_heatmap(
    weights_history: dict[str, dict[str, float]],
    top_n: int = 15,
    height: int = 400,
) -> go.Figure | None:
    """Heatmap of portfolio weights over rebalance dates."""
    if not weights_history:
        return None

    dates = sorted(weights_history.keys())
    all_tickers = set()
    for w in weights_history.values():
        all_tickers.update(w.keys())

    # Rank by average weight, keep top_n
    avg_w = {t: np.mean([weights_history[d].get(t, 0) for d in dates]) for t in all_tickers}
    top = sorted(avg_w, key=lambda t: avg_w[t], reverse=True)[:top_n]

    z = [[weights_history[d].get(t, 0) * 100 for d in dates] for t in top]
    short_dates = [d[:7] for d in dates]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=short_dates,
        y=[t.replace(".NS", "").replace("-B", "") for t in top],
        colorscale=[[0, COLORS["surface"]], [1, CHART_COLORS["portfolio"]]],
        showscale=True,
        colorbar=dict(
            ticksuffix="%",
            tickfont=dict(size=10, color=COLORS["muted"]),
            bgcolor=COLORS["surface2"],
        ),
        hovertemplate="%{y} | %{x}<br>Weight: %{z:.1f}%<extra></extra>",
    ))

    apply_plotly_theme(fig, title="Portfolio Weight History (Top Holdings)", height=height)
    fig.update_layout(xaxis_title="Rebalance Date", yaxis_title="Ticker")
    return fig


# ------------------------------------------------------------------
# Band width distribution
# ------------------------------------------------------------------

def band_width_histogram(
    forecast_records: pd.DataFrame,
    market: str,
    height: int = 280,
) -> go.Figure:
    """Histogram of quantile band widths — shows uncertainty distribution."""
    if forecast_records.empty or "band_width" not in forecast_records.columns:
        return go.Figure()

    bw = forecast_records["band_width"].dropna() * 100
    color = COLORS["india"] if market == "india" else COLORS["us"]

    fig = go.Figure(go.Histogram(
        x=bw,
        nbinsx=30,
        marker_color=color,
        opacity=0.8,
        name="Band Width",
    ))
    fig.add_vline(
        x=float(bw.median()), line=dict(color=COLORS["accent"], dash="dash", width=1.5),
        annotation_text=f"Median: {bw.median():.1f}%",
        annotation_font=dict(color=COLORS["accent"], size=11),
    )
    fig.update_xaxes(title="Band Width (q90 − q10) in %")
    fig.update_yaxes(title="Count")
    apply_plotly_theme(fig, title="Uncertainty Band Width Distribution", height=height)
    return fig
