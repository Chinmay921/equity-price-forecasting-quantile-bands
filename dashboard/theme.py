"""
OLED dark design system tokens for the TimesFM Quantile Portfolio dashboard.

Design decisions:
  Style:      Dark Mode (OLED) — deep black, high contrast, eye-friendly
  Primary:    #1E40AF  (deep blue — trust, finance)
  Secondary:  #3B82F6  (medium blue — data lines)
  Accent:     #D97706  (amber — highlights, quantile bands)
  Positive:   #10B981  (emerald — gains, coverage)
  Negative:   #EF4444  (red — losses, drawdown)
  Typography: Fira Code (data/numbers) + Inter (UI text)
"""

# ------------------------------------------------------------------
# Color tokens
COLORS = {
    "bg":          "#0D1117",   # OLED near-black
    "surface":     "#161B22",   # card/panel background
    "surface2":    "#1C2128",   # elevated surface
    "border":      "#21262D",   # subtle divider
    "primary":     "#1E40AF",   # deep blue
    "secondary":   "#3B82F6",   # medium blue
    "accent":      "#D97706",   # amber
    "positive":    "#10B981",   # green (gains, good coverage)
    "negative":    "#EF4444",   # red (losses, drawdown)
    "warning":     "#F59E0B",   # yellow (caution)
    "text":        "#E6EDF3",   # primary text
    "muted":       "#8B949E",   # secondary/caption text
    "india":       "#F97316",   # orange — India market identity
    "us":          "#3B82F6",   # blue — US market identity
}

# Chart-specific palette (colorblind-aware: differs in hue AND lightness)
CHART_COLORS = {
    "portfolio":   "#3B82F6",   # blue — TimesFM-MV strategy
    "equal_wt":    "#8B949E",   # gray — equal weight benchmark
    "momentum":    "#F59E0B",   # amber — momentum benchmark
    "buy_hold":    "#6B7280",   # cool gray — buy-and-hold
    "india":       "#F97316",   # orange — India series
    "us":          "#3B82F6",   # blue — US series
    "band_fill":   "rgba(59,130,246,0.12)",   # quantile band fill
    "band_edge":   "rgba(59,130,246,0.35)",   # quantile band boundary
}

PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_PAPER_BG = COLORS["bg"]
PLOTLY_PLOT_BG  = COLORS["surface"]
PLOTLY_GRID     = COLORS["border"]
PLOTLY_FONT     = dict(family="Fira Code, monospace", color=COLORS["text"], size=12)

# ------------------------------------------------------------------
# Streamlit global CSS (injected once in app.py)
GLOBAL_CSS = f"""
<style>
  /* OLED base */
  .stApp {{
    background-color: {COLORS['bg']};
    color: {COLORS['text']};
  }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background-color: {COLORS['surface']};
    border-right: 1px solid {COLORS['border']};
  }}

  /* Metric cards */
  div[data-testid="metric-container"] {{
    background-color: {COLORS['surface']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 16px 20px;
  }}
  div[data-testid="metric-container"] label {{
    color: {COLORS['muted']} !important;
    font-size: 11px !important;
    font-family: 'Fira Code', monospace !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }}
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {COLORS['text']} !important;
    font-family: 'Fira Code', monospace !important;
    font-size: 24px !important;
    font-weight: 600 !important;
  }}

  /* Section headers */
  h1, h2, h3 {{
    color: {COLORS['text']} !important;
    font-family: 'Fira Code', monospace !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
  }}
  h2 {{
    border-bottom: 1px solid {COLORS['border']};
    padding-bottom: 8px;
    margin-top: 32px;
  }}

  /* Info/warning banners */
  div[data-testid="stInfo"] {{
    background-color: rgba(59,130,246,0.1);
    border: 1px solid {COLORS['secondary']};
    border-radius: 6px;
  }}

  /* Tabs */
  div[data-testid="stTabs"] button {{
    font-family: 'Fira Code', monospace !important;
    color: {COLORS['muted']} !important;
    font-size: 13px !important;
  }}
  div[data-testid="stTabs"] button[aria-selected="true"] {{
    color: {COLORS['secondary']} !important;
    border-bottom-color: {COLORS['secondary']} !important;
  }}

  /* Selectbox / widget labels */
  label[data-testid="stWidgetLabel"] {{
    color: {COLORS['muted']} !important;
    font-family: 'Fira Code', monospace !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}

  /* Dataframe */
  div[data-testid="stDataFrame"] {{
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
  }}

  /* Divider */
  hr {{
    border-color: {COLORS['border']} !important;
    margin: 24px 0;
  }}

  /* Caption / helper text */
  .caption-text {{
    color: {COLORS['muted']};
    font-size: 11px;
    font-family: 'Fira Code', monospace;
    letter-spacing: 0.04em;
  }}

  /* KPI delta positive/negative */
  div[data-testid="stMetricDelta"] svg {{ display: none; }}
  div[data-testid="stMetricDelta"] div {{ font-family: 'Fira Code', monospace !important; }}

  /* Market badge */
  .market-badge {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-family: 'Fira Code', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
  }}
  .badge-india {{
    background: rgba(249,115,22,0.15);
    color: {COLORS['india']};
    border: 1px solid rgba(249,115,22,0.3);
  }}
  .badge-us {{
    background: rgba(59,130,246,0.15);
    color: {COLORS['us']};
    border: 1px solid rgba(59,130,246,0.3);
  }}

  /* Font import */
  @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');
  body {{ font-family: 'Inter', sans-serif; }}
</style>
"""


def apply_plotly_theme(fig, title: str = "", height: int = 380):
    """Apply consistent dark theme to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0),
        paper_bgcolor=PLOTLY_PAPER_BG,
        plot_bgcolor=PLOTLY_PLOT_BG,
        font=PLOTLY_FONT,
        height=height,
        margin=dict(l=12, r=12, t=40 if title else 16, b=12),
        legend=dict(
            bgcolor=COLORS["surface2"],
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis=dict(
            gridcolor=PLOTLY_GRID,
            showgrid=True,
            zeroline=False,
            tickfont=dict(size=10, color=COLORS["muted"]),
        ),
        yaxis=dict(
            gridcolor=PLOTLY_GRID,
            showgrid=True,
            zeroline=False,
            tickfont=dict(size=10, color=COLORS["muted"]),
        ),
        hovermode="x unified",
    )
    return fig
