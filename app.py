"""
app.py
------
Ultra-Premium Streamlit Factor Backtest Dashboard for Indian Equities (Nifty Universe).
Features: Glassmorphism UI, Rolling Metrics, Factor IC, Multi-Strategy Comparison,
          Stock Attribution, Custom CSS Animations & Institutional Analytics.

Run locally:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.backtest import run_backtest
from src.data_pipeline import fetch_price_history, load_universe
from src.factors import (
    combine_factors,
    low_volatility,
    momentum_12_1,
    pivot_prices,
    value_proxy,
    zscore_cross_sectional,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="QUANTIQ // Factor Backtest Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# PREMIUM CSS
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(15,23,42,0.98) 0%, rgba(7,10,19,1) 100%);
    }

    /* Pulse dot */
    .pulse-dot {
        display: inline-block; width:10px; height:10px; border-radius:50%;
        background:#00F5A0; box-shadow:0 0 0 0 rgba(0,245,160,.7);
        animation:pulse 1.8s infinite; margin-right:8px;
    }
    @keyframes pulse {
        0%   { transform:scale(.95); box-shadow:0 0 0 0 rgba(0,245,160,.7); }
        70%  { transform:scale(1);   box-shadow:0 0 0 10px rgba(0,245,160,0); }
        100% { transform:scale(.95); box-shadow:0 0 0 0 rgba(0,245,160,0); }
    }

    /* Shimmer slide-in for cards */
    @keyframes slideIn {
        from { opacity:0; transform:translateY(14px); }
        to   { opacity:1; transform:translateY(0); }
    }
    .glass-card {
        background:rgba(18,24,38,.65); backdrop-filter:blur(16px);
        -webkit-backdrop-filter:blur(16px); border:1px solid rgba(255,255,255,.07);
        border-radius:16px; padding:20px; margin-bottom:15px;
        transition:all .3s cubic-bezier(.4,0,.2,1);
        box-shadow:0 10px 30px -10px rgba(0,0,0,.5);
        animation: slideIn 0.5s ease both;
    }
    .glass-card:hover {
        border-color:rgba(0,212,255,.25); transform:translateY(-3px);
        box-shadow:0 15px 35px -10px rgba(0,212,255,.15);
    }

    /* Badge */
    .badge-live {
        background:rgba(0,245,160,.12); border:1px solid rgba(0,245,160,.3);
        color:#00F5A0; padding:5px 14px; border-radius:20px;
        font-size:.8rem; font-weight:700; letter-spacing:.05em;
        display:inline-flex; align-items:center;
    }
    .badge-warn {
        background:rgba(251,191,36,.12); border:1px solid rgba(251,191,36,.3);
        color:#FBB024; padding:5px 14px; border-radius:20px;
        font-size:.8rem; font-weight:700; letter-spacing:.05em;
        display:inline-flex; align-items:center;
    }
    /* Typography */
    .hero-title {
        font-size:2.4rem; font-weight:800;
        background:linear-gradient(135deg,#FFFFFF 0%,#94A3B8 100%);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        margin-bottom:.2rem;
    }
    .hero-subtitle { color:#64748B; font-size:1rem; font-weight:500; margin-bottom:1.5rem; }

    .metric-label {
        color:#94A3B8; font-size:.85rem; font-weight:600;
        text-transform:uppercase; letter-spacing:.06em;
    }
    .metric-val { font-size:1.85rem; font-weight:800; color:#F8FAFC; margin:6px 0; }
    .metric-mono { font-family:'JetBrains Mono', monospace; }

    .trend-pill-pos { background:rgba(0,245,160,.15); color:#00F5A0; padding:3px 8px; border-radius:6px; font-size:.78rem; font-weight:700; }
    .trend-pill-neg { background:rgba(255,75,75,.15);  color:#FF5252; padding:3px 8px; border-radius:6px; font-size:.78rem; font-weight:700; }
    .trend-pill-neu { background:rgba(148,163,184,.12); color:#94A3B8; padding:3px 8px; border-radius:6px; font-size:.78rem; font-weight:700; }

    .section-title {
        font-size:1.25rem; font-weight:700; color:#E2E8F0;
        margin:1.8rem 0 1rem 0; display:flex; align-items:center; gap:10px;
        border-left:3px solid #00D2FF; padding-left:12px;
    }

    /* Info callout strip */
    .info-strip {
        background:rgba(0,210,255,.07); border:1px solid rgba(0,210,255,.18);
        border-radius:10px; padding:10px 16px; color:#94A3B8;
        font-size:.83rem; margin-bottom:14px;
    }

    section[data-testid="stSidebar"] {
        background:rgba(11,15,25,.95); border-right:1px solid rgba(255,255,255,.06);
    }

    .stTabs [data-baseweb="tab-list"] { gap:10px; background-color:transparent; }
    .stTabs [data-baseweb="tab"] {
        height:44px; background-color:rgba(30,41,59,.5); border-radius:10px;
        color:#94A3B8; font-weight:600; border:1px solid rgba(255,255,255,.05);
        padding:0 18px; transition:all .2s ease;
    }
    .stTabs [aria-selected="true"] {
        background:linear-gradient(135deg,rgba(0,210,255,.2) 0%,rgba(58,123,213,.2) 100%) !important;
        border:1px solid #00D2FF !important; color:#00D2FF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

@st.cache_data(show_spinner="Fetching market price data...")
def load_price_data(tickers: list[str], start_date: str) -> pd.DataFrame:
    df_long = fetch_price_history(tickers, start=start_date)
    return pivot_prices(df_long, col="close")


def compute_monthly_returns_heatmap(equity_curve: pd.Series) -> pd.DataFrame:
    daily_rets = equity_curve.pct_change().dropna()
    monthly = (1 + daily_rets).groupby([daily_rets.index.year, daily_rets.index.month]).prod() - 1
    monthly_df = monthly.unstack(level=1) * 100
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly_df.columns = [month_names[m - 1] for m in monthly_df.columns]
    return monthly_df.round(2)


def compute_rolling_sharpe(returns: pd.Series, window: int = 126) -> pd.Series:
    """Rolling annualized Sharpe ratio."""
    rolling_mean = returns.rolling(window).mean()
    rolling_std  = returns.rolling(window).std()
    return (rolling_mean / rolling_std.replace(0, np.nan)) * np.sqrt(252)


def compute_rolling_alpha_beta(
    strat_rets: pd.Series, bmk_rets: pd.Series, window: int = 126
) -> tuple[pd.Series, pd.Series]:
    """Rolling OLS Alpha (annualised) and Beta vs benchmark."""
    alpha_series = pd.Series(np.nan, index=strat_rets.index)
    beta_series  = pd.Series(np.nan, index=strat_rets.index)

    for i in range(window, len(strat_rets)):
        y = strat_rets.iloc[i - window : i].values
        x = bmk_rets.iloc[i - window : i].values
        x_m = np.c_[np.ones(len(x)), x]
        try:
            coeffs, _, _, _ = np.linalg.lstsq(x_m, y, rcond=None)
            alpha_series.iloc[i] = coeffs[0] * 252       # annualise daily alpha
            beta_series.iloc[i]  = coeffs[1]
        except Exception:
            pass

    return alpha_series, beta_series


def compute_factor_ic(
    factor_scores: pd.DataFrame, prices: pd.DataFrame, forward_days: int = 21
) -> pd.Series:
    """
    Spearman rank IC: correlation between today's z-score rank and forward 21-day return rank.
    Positive IC means the factor is predictive.
    """
    fwd_returns = prices.pct_change(forward_days).shift(-forward_days)
    ic_values = {}

    for date in factor_scores.index:
        scores_row = factor_scores.loc[date].dropna()
        if date not in fwd_returns.index:
            continue
        fwd_row = fwd_returns.loc[date].dropna()
        common = scores_row.index.intersection(fwd_row.index)
        if len(common) < 5:
            continue
        score_rank = scores_row.loc[common].rank()
        fwd_rank   = fwd_row.loc[common].rank()
        corr = score_rank.corr(fwd_rank, method="spearman")
        ic_values[date] = corr

    return pd.Series(ic_values).sort_index()


def compute_stock_contribution(
    holdings_df: pd.DataFrame, prices: pd.DataFrame
) -> pd.DataFrame:
    """Calculate each ticker's contribution to total strategy performance."""
    contribs = []
    for ticker, grp in holdings_df.groupby("ticker"):
        total_contrib = 0.0
        for _, row in grp.iterrows():
            date = row["date"]
            weight = row["weight"]
            # find next rebalance date return for this stock
            if ticker in prices.columns and date in prices.index:
                future_idx = prices.index[prices.index > date]
                if len(future_idx) > 0:
                    end_date = future_idx[min(20, len(future_idx) - 1)]
                    if prices.loc[date, ticker] > 0:
                        ret = prices.loc[end_date, ticker] / prices.loc[date, ticker] - 1
                        total_contrib += weight * ret
        contribs.append({"ticker": ticker, "contribution": total_contrib})

    df = pd.DataFrame(contribs).sort_values("contribution", ascending=True)
    return df


def kpi_card(title, val_str, sub_str, is_pos=None):
    if is_pos is True:
        pill = "trend-pill-pos"
    elif is_pos is False:
        pill = "trend-pill-neg"
    else:
        pill = "trend-pill-neu"
    return f"""
    <div class="glass-card">
        <div class="metric-label">{title}</div>
        <div class="metric-val metric-mono">{val_str}</div>
        <div><span class="{pill}">{sub_str}</span></div>
    </div>
    """

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.markdown(
    "<h2 style='color:#F8FAFC;font-weight:800;margin-bottom:0'>QUANTIQ // LAB</h2>"
    "<p style='color:#64748B;font-size:.82rem'>FACTOR BACKTEST STUDIO</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

st.sidebar.markdown("### 1️⃣ Market Scope & Setup")
start_year = st.sidebar.selectbox("Historical Start Year", [2018, 2019, 2020, 2021, 2022], index=2)
start_date = f"{start_year}-01-01"

universe_all = load_universe()
universe_size = st.sidebar.slider("Nifty Universe Tickers", 10, len(universe_all), min(50, len(universe_all)), 5)
selected_universe = universe_all[:universe_size]

if st.sidebar.button("⚡ Force Refresh Market Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 2️⃣ Multi-Factor Model Weights")
st.sidebar.caption("Fine-tune cross-sectional factor weights to engineer your alpha vector.")

w_mom = st.sidebar.slider("🚀 Momentum (12-1M Return)",      0.0, 1.0, 0.40, 0.05)
w_vol = st.sidebar.slider("🛡️ Low Volatility (6M Inv-Vol)", 0.0, 1.0, 0.30, 0.05)
w_val = st.sidebar.slider("💎 Value Proxy (52W Peak Disc.)", 0.0, 1.0, 0.30, 0.05)

if w_mom + w_vol + w_val == 0:
    st.sidebar.error("⚠️ At least one factor weight must be > 0.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown("### 3️⃣ Execution Rules")

rebal_choice = st.sidebar.selectbox("Rebalance Frequency", ["Monthly", "Quarterly"], index=0)
rebal_freq = "M" if rebal_choice == "Monthly" else "Q"

top_pct_label = st.sidebar.selectbox("Portfolio Size (Top Cutoff)", ["Top 10%", "Top 20%", "Top 30%", "Top 40%"], index=1)
top_pct = {"Top 10%": 0.10, "Top 20%": 0.20, "Top 30%": 0.30, "Top 40%": 0.40}[top_pct_label]

txn_cost_bps = st.sidebar.slider("Transaction Fee & Slippage (bps)", 0, 50, 10, 5)

st.sidebar.markdown("---")
st.sidebar.markdown("### 4️⃣ Rolling Window Settings")
rolling_window_months = st.sidebar.selectbox("Rolling Metrics Window", ["3 Months", "6 Months", "12 Months"], index=1)
rolling_window = {"3 Months": 63, "6 Months": 126, "12 Months": 252}[rolling_window_months]

ic_forward_days = st.sidebar.selectbox("IC Forward Return Period", ["10 Days", "21 Days (1M)", "42 Days (2M)"], index=1)
ic_fwd = {"10 Days": 10, "21 Days (1M)": 21, "42 Days (2M)": 42}[ic_forward_days]

# ─────────────────────────────────────────────
# LOAD DATA & COMPUTE FACTORS
# ─────────────────────────────────────────────
try:
    prices = load_price_data(selected_universe, start_date)
except Exception as e:
    st.error(f"Error loading price dataset: {e}")
    st.stop()

if prices.empty or len(prices) < 50:
    st.warning("Insufficient data for the selected parameters.")
    st.stop()

f_mom = momentum_12_1(prices)
f_vol = low_volatility(prices)
f_val = value_proxy(prices)

factor_dict  = {"momentum": f_mom, "low_vol": f_vol, "value": f_val}
weight_dict  = {"momentum": w_mom, "low_vol": w_vol, "value": w_val}
composite    = combine_factors(factor_dict, weight_dict)

# Primary backtest
bt = run_backtest(prices=prices, factor_scores=composite, rebalance_freq=rebal_freq,
                  top_pct=top_pct, txn_cost_bps=float(txn_cost_bps))

strat_m   = bt["strategy_metrics"]
bmk_m     = bt["benchmark_metrics"]
eq_curve  = bt["equity_curve"]
bmk_curve = bt["benchmark_curve"]
strat_dd  = bt["strategy_drawdown"]
bmk_dd    = bt["benchmark_drawdown"]
holdings_df = bt["holdings_df"]

strat_rets = eq_curve.pct_change().dropna()
bmk_rets   = bmk_curve.pct_change().dropna()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
h_left, h_right = st.columns([3, 1])
with h_left:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
            <span class="badge-live"><span class="pulse-dot"></span>ENGINE ACTIVE</span>
            <span style="color:#64748B;font-weight:600;font-size:.85rem">INDIAN EQUITIES // NIFTY UNIVERSE</span>
        </div>
        <div class="hero-title">Quantitative Multi-Factor Backtest</div>
        <div class="hero-subtitle">Systematic Portfolio Simulation &amp; Risk-Adjusted Performance Engine</div>
        """,
        unsafe_allow_html=True,
    )

with h_right:
    st.markdown(
        f"""
        <div style="background:rgba(30,41,59,.4);border:1px solid rgba(255,255,255,.08);padding:14px 18px;border-radius:12px;text-align:right">
            <div style="color:#64748B;font-size:.78rem;font-weight:700;text-transform:uppercase">Active Universe</div>
            <div style="color:#00D2FF;font-size:1.4rem;font-weight:800">{len(prices.columns)} Tickers</div>
            <div style="color:#94A3B8;font-size:.78rem">{prices.index[0].strftime('%b %Y')} → {prices.index[-1].strftime('%b %Y')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# KPI CARDS (7)
# ─────────────────────────────────────────────
cagr_diff   = (strat_m["CAGR"] - bmk_m["CAGR"]) * 100
sharpe_diff = strat_m["Sharpe Ratio"] - bmk_m["Sharpe Ratio"]
mdd_diff    = (strat_m["Max Drawdown"] - bmk_m["Max Drawdown"]) * 100
vol_diff    = (strat_m["Volatility"] - bmk_m["Volatility"]) * 100
calmar      = strat_m["Calmar Ratio"]

k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
k1.markdown(kpi_card("Strategy CAGR",   f"{strat_m['CAGR']*100:.2f}%",           f"{cagr_diff:+.2f}% α", cagr_diff >= 0),   unsafe_allow_html=True)
k2.markdown(kpi_card("Sharpe Ratio",    f"{strat_m['Sharpe Ratio']:.2f}",         f"{sharpe_diff:+.2f} vs Bmk", sharpe_diff >= 0), unsafe_allow_html=True)
k3.markdown(kpi_card("Sortino Ratio",   f"{strat_m['Sortino Ratio']:.2f}",         "Downside Adj", strat_m["Sortino Ratio"] > 1), unsafe_allow_html=True)
k4.markdown(kpi_card("Max Drawdown",    f"{strat_m['Max Drawdown']*100:.2f}%",    f"{mdd_diff:+.2f}% vs Bmk", mdd_diff >= 0), unsafe_allow_html=True)
k5.markdown(kpi_card("Calmar Ratio",    f"{calmar:.2f}",                           "CAGR / Max DD", calmar > 0.5),  unsafe_allow_html=True)
k6.markdown(kpi_card("Annualised Vol",  f"{strat_m['Volatility']*100:.2f}%",      f"{vol_diff:+.2f}% vs Bmk", vol_diff <= 0), unsafe_allow_html=True)
k7.markdown(kpi_card("Daily Win Rate",  f"{strat_m['Win Rate']*100:.1f}%",         "Positive Days", strat_m["Win Rate"] > 0.5), unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PERFORMANCE CHART
# ─────────────────────────────────────────────
st.markdown("<div class='section-title'>📈 Performance & Growth Trajectory</div>", unsafe_allow_html=True)

fig_perf = go.Figure()
fig_perf.add_trace(go.Scatter(x=eq_curve.index, y=eq_curve.values, mode="lines",
    name="Multi-Factor Strategy", line=dict(color="#00F5A0", width=2.8),
    fill="tozeroy", fillcolor="rgba(0,245,160,.06)",
    hovertemplate="<b>Strategy</b>: %{y:.3f}x<extra></extra>"))
fig_perf.add_trace(go.Scatter(x=bmk_curve.index, y=bmk_curve.values, mode="lines",
    name="Benchmark (Nifty EW)", line=dict(color="#00D2FF", width=2, dash="dash"),
    hovertemplate="<b>Benchmark</b>: %{y:.3f}x<extra></extra>"))
fig_perf.update_layout(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
    height=440, margin=dict(l=15,r=15,t=30,b=15), hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                font=dict(size=12,color="#E2E8F0"), bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
    yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Portfolio Multiplier ($1.00 base)"),
)
st.plotly_chart(fig_perf, use_container_width=True)

# DRAWDOWN
st.markdown("<div class='section-title'>🔻 Risk & Underwater Drawdown Analysis</div>", unsafe_allow_html=True)
fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(x=strat_dd.index, y=strat_dd.values*100, mode="lines",
    name="Strategy DD", fill="tozeroy", fillcolor="rgba(255,82,82,.18)",
    line=dict(color="#FF5252",width=1.8),
    hovertemplate="<b>Strategy DD</b>: %{y:.2f}%<extra></extra>"))
fig_dd.add_trace(go.Scatter(x=bmk_dd.index, y=bmk_dd.values*100, mode="lines",
    name="Benchmark DD", line=dict(color="#64748B",width=1.4,dash="dot"),
    hovertemplate="<b>Bmk DD</b>: %{y:.2f}%<extra></extra>"))
fig_dd.update_layout(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
    height=240, margin=dict(l=15,r=15,t=20,b=15), hovermode="x unified",
    legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1,bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
    yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Drawdown (%)"),
)
st.plotly_chart(fig_dd, use_container_width=True)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
t1, t2, t3, t4, t5, t6, t7 = st.tabs([
    "🗓️ Monthly Returns",
    "📉 Rolling Metrics",
    "🔬 Factor IC",
    "🔀 Strategy Comparison",
    "💼 Holdings",
    "⚡ Factor Profile",
    "📊 Risk Statistics",
])

# ──── TAB 1: Monthly Heatmap ────
with t1:
    st.markdown("#### Monthly Return Distribution (%)")
    st.markdown("<div class='info-strip'>Color scale: <b style='color:#FF3366'>Red</b> = loss month, <b style='color:#00F5A0'>Green</b> = gain month</div>", unsafe_allow_html=True)
    monthly_df = compute_monthly_returns_heatmap(eq_curve)
    fig_heat = px.imshow(
        monthly_df, text_auto=".1f", aspect="auto", template="plotly_dark",
        color_continuous_scale=[[0,"#FF3366"],[0.5,"#1E293B"],[1,"#00F5A0"]],
        color_continuous_midpoint=0,
    )
    fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=340, margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig_heat, use_container_width=True)

# ──── TAB 2: Rolling Metrics ────
with t2:
    st.markdown(f"#### Rolling {rolling_window_months} Performance Metrics")
    st.markdown(
        f"<div class='info-strip'>All rolling windows use {rolling_window} trading days. "
        "Alpha is annualized daily outperformance. Beta measures portfolio sensitivity to the benchmark.</div>",
        unsafe_allow_html=True,
    )

    with st.spinner("Computing rolling metrics…"):
        roll_sharpe_strat = compute_rolling_sharpe(strat_rets, rolling_window)
        roll_sharpe_bmk   = compute_rolling_sharpe(bmk_rets,   rolling_window)
        roll_alpha, roll_beta = compute_rolling_alpha_beta(strat_rets, bmk_rets, rolling_window)

    # Rolling Sharpe
    fig_rs = go.Figure()
    fig_rs.add_trace(go.Scatter(x=roll_sharpe_strat.index, y=roll_sharpe_strat.values,
        mode="lines", name="Strategy Rolling Sharpe", line=dict(color="#00F5A0", width=2)))
    fig_rs.add_trace(go.Scatter(x=roll_sharpe_bmk.index, y=roll_sharpe_bmk.values,
        mode="lines", name="Benchmark Rolling Sharpe", line=dict(color="#00D2FF", width=1.5, dash="dash")))
    fig_rs.add_hline(y=1.0, line=dict(color="rgba(255,255,255,.2)", dash="dot"), annotation_text="Sharpe=1")
    fig_rs.add_hline(y=0.0, line=dict(color="rgba(255,75,75,.4)", dash="dot"),  annotation_text="Break-even")
    fig_rs.update_layout(
        title=dict(text="Rolling Sharpe Ratio", font=dict(color="#E2E8F0")),
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
        height=300, margin=dict(l=15,r=15,t=40,b=15), hovermode="x unified",
        legend=dict(orientation="h",y=1.12,xanchor="right",x=1,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
        yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Sharpe Ratio"),
    )
    st.plotly_chart(fig_rs, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_alpha = go.Figure()
        fig_alpha.add_trace(go.Scatter(x=roll_alpha.index, y=roll_alpha.values, mode="lines",
            name="Rolling Alpha (Ann.)", line=dict(color="#A78BFA", width=2),
            fill="tozeroy", fillcolor="rgba(167,139,250,.08)"))
        fig_alpha.add_hline(y=0, line=dict(color="rgba(255,75,75,.5)", dash="dot"))
        fig_alpha.update_layout(
            title=dict(text="Rolling Alpha (Annualised %)", font=dict(color="#E2E8F0")),
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
            height=270, margin=dict(l=15,r=15,t=40,b=15), hovermode="x unified",
            xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Alpha"),
        )
        st.plotly_chart(fig_alpha, use_container_width=True)

    with col_b:
        fig_beta = go.Figure()
        fig_beta.add_trace(go.Scatter(x=roll_beta.index, y=roll_beta.values, mode="lines",
            name="Rolling Beta", line=dict(color="#FB923C", width=2)))
        fig_beta.add_hline(y=1.0, line=dict(color="rgba(255,255,255,.3)", dash="dot"), annotation_text="β=1 (Market)")
        fig_beta.update_layout(
            title=dict(text="Rolling Beta vs Benchmark", font=dict(color="#E2E8F0")),
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
            height=270, margin=dict(l=15,r=15,t=40,b=15), hovermode="x unified",
            xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Beta"),
        )
        st.plotly_chart(fig_beta, use_container_width=True)

# ──── TAB 3: Factor IC ────
with t3:
    st.markdown("#### Factor Information Coefficient (IC) Analysis")
    st.markdown(
        f"<div class='info-strip'>"
        f"IC measures the <b>predictive power</b> of the composite factor signal. "
        f"Positive IC = factor ranks correctly predict {ic_forward_days}-day future returns. "
        f"Institutional standard: Mean IC > 0.05 is considered a valid signal.</div>",
        unsafe_allow_html=True,
    )

    with st.spinner("Computing factor IC…"):
        ic_series = compute_factor_ic(composite, prices, forward_days=ic_fwd)

    if ic_series.empty:
        st.warning("Not enough data to compute IC. Try extending the start year.")
    else:
        ic_mean   = ic_series.mean()
        ic_std    = ic_series.std()
        icir      = ic_mean / ic_std if ic_std > 0 else 0
        pos_pct   = (ic_series > 0).mean() * 100

        ic1, ic2, ic3, ic4 = st.columns(4)
        ic1.markdown(kpi_card("Mean IC",    f"{ic_mean:.4f}", "Signal Strength", ic_mean > 0.03), unsafe_allow_html=True)
        ic2.markdown(kpi_card("IC Std Dev", f"{ic_std:.4f}", "IC Volatility", None), unsafe_allow_html=True)
        ic3.markdown(kpi_card("ICIR",       f"{icir:.3f}",   "IC Info Ratio", icir > 0.3),        unsafe_allow_html=True)
        ic4.markdown(kpi_card("Positive IC%", f"{pos_pct:.1f}%", "% Months Positive", pos_pct > 55), unsafe_allow_html=True)

        ic_rolling = ic_series.rolling(6).mean()

        fig_ic = go.Figure()
        colors = ["#00F5A0" if v >= 0 else "#FF5252" for v in ic_series.values]
        fig_ic.add_trace(go.Bar(x=ic_series.index, y=ic_series.values,
            marker_color=colors, name="Monthly IC", opacity=0.65))
        fig_ic.add_trace(go.Scatter(x=ic_rolling.index, y=ic_rolling.values, mode="lines",
            name="6M Rolling IC", line=dict(color="#FBB024", width=2.5)))
        fig_ic.add_hline(y=0,    line=dict(color="rgba(255,255,255,.25)", dash="dot"))
        fig_ic.add_hline(y=0.05, line=dict(color="rgba(0,245,160,.3)", dash="dash"), annotation_text="IC=0.05 (strong)")
        fig_ic.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
            height=360, margin=dict(l=15,r=15,t=20,b=15), hovermode="x unified",
            legend=dict(orientation="h",y=1.1,xanchor="right",x=1,bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Rank Correlation (IC)"),
        )
        st.plotly_chart(fig_ic, use_container_width=True)

        # IC Distribution
        fig_ic_dist = px.histogram(
            ic_series, nbins=30, title="IC Distribution",
            color_discrete_sequence=["#00D2FF"], template="plotly_dark",
        )
        fig_ic_dist.add_vline(x=ic_mean, line=dict(color="#FBB024", dash="dash"), annotation_text=f"μ={ic_mean:.4f}")
        fig_ic_dist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
            height=240, margin=dict(l=15,r=15,t=40,b=15),
            xaxis_title="IC Value", yaxis_title="Frequency",
        )
        st.plotly_chart(fig_ic_dist, use_container_width=True)

# ──── TAB 4: Strategy Comparison ────
with t4:
    st.markdown("#### Multi-Strategy Scenario Comparison")
    st.markdown(
        "<div class='info-strip'>Three pre-built strategies are simulated simultaneously using the same universe, "
        "rebalance frequency, and transaction costs. Blended uses your current sidebar weights.</div>",
        unsafe_allow_html=True,
    )

    with st.spinner("Running comparison backtests…"):
        # Pure Momentum
        bt_mom = run_backtest(prices=prices,
            factor_scores=zscore_cross_sectional(f_mom.fillna(0)),
            rebalance_freq=rebal_freq, top_pct=top_pct, txn_cost_bps=float(txn_cost_bps))
        # Pure Low-Vol
        bt_vol = run_backtest(prices=prices,
            factor_scores=zscore_cross_sectional(f_vol.fillna(0)),
            rebalance_freq=rebal_freq, top_pct=top_pct, txn_cost_bps=float(txn_cost_bps))
        # Custom Blended = current sidebar weights (already in `bt`)

    fig_cmp = go.Figure()
    traces = [
        (bt_mom["equity_curve"], "Pure Momentum",    "#F59E0B"),
        (bt_vol["equity_curve"], "Pure Low-Vol",     "#A78BFA"),
        (bt["equity_curve"],     "Blended (Custom)", "#00F5A0"),
        (bmk_curve,              "Benchmark (EW)",   "#00D2FF"),
    ]
    for curve, name, color in traces:
        dash = "dash" if name.startswith("Bench") else "solid"
        fig_cmp.add_trace(go.Scatter(x=curve.index, y=curve.values, mode="lines",
            name=name, line=dict(color=color, width=2.2, dash=dash)))
    fig_cmp.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
        height=420, margin=dict(l=15,r=15,t=30,b=15), hovermode="x unified",
        legend=dict(orientation="h",y=1.08,xanchor="right",x=1,bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)"),
        yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,.05)",title="Portfolio Value ($1.00 base)"),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Comparison table
    st.markdown("#### Scenario Metrics Side-by-Side")
    rows = []
    for curve, name, bt_res in [
        (bt_mom["equity_curve"], "Pure Momentum",    bt_mom),
        (bt_vol["equity_curve"], "Pure Low-Vol",     bt_vol),
        (bt["equity_curve"],     "Blended (Custom)", bt),
    ]:
        m = bt_res["strategy_metrics"]
        rows.append({
            "Strategy":       name,
            "CAGR":           f"{m['CAGR']*100:.2f}%",
            "Sharpe":         f"{m['Sharpe Ratio']:.2f}",
            "Sortino":        f"{m['Sortino Ratio']:.2f}",
            "Max DD":         f"{m['Max Drawdown']*100:.2f}%",
            "Calmar":         f"{m['Calmar Ratio']:.2f}",
            "Volatility":     f"{m['Volatility']*100:.2f}%",
            "Win Rate":       f"{m['Win Rate']*100:.1f}%",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # Stock Contribution
    st.markdown("#### 🏅 Individual Stock Contribution to Strategy Performance")
    st.markdown("<div class='info-strip'>Shows each ticker's weighted contribution to strategy total return across all rebalance periods.</div>", unsafe_allow_html=True)

    if not holdings_df.empty:
        with st.spinner("Computing stock attribution…"):
            contrib_df = compute_stock_contribution(holdings_df, prices)

        colors_contrib = ["#00F5A0" if v >= 0 else "#FF5252" for v in contrib_df["contribution"]]
        fig_attr = go.Figure(go.Bar(
            x=contrib_df["contribution"] * 100,
            y=contrib_df["ticker"],
            orientation="h",
            marker_color=colors_contrib,
            text=[f"{v:.2f}%" for v in contrib_df["contribution"] * 100],
            textposition="outside",
        ))
        fig_attr.add_vline(x=0, line=dict(color="rgba(255,255,255,.3)", width=1))
        fig_attr.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.6)",
            height=max(300, len(contrib_df) * 22),
            margin=dict(l=15, r=60, t=20, b=15),
            xaxis=dict(title="Contribution to Strategy Return (%)", showgrid=True, gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_attr, use_container_width=True)

# ──── TAB 5: Holdings ────
with t5:
    if not holdings_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            latest_dt = holdings_df["date"].max()
            latest_pos = holdings_df[holdings_df["date"] == latest_dt].sort_values("rank")
            st.markdown(f"#### Active Holdings (As of {latest_dt.strftime('%d %b %Y')})")
            formatted = latest_pos.copy()
            formatted["weight"] = (formatted["weight"] * 100).map("{:.2f}%".format)
            formatted["factor_score"] = formatted["factor_score"].map("{:+.3f}".format)
            formatted = formatted.rename(columns={"rank":"Rank","ticker":"Ticker","weight":"Weight","factor_score":"Score"})
            st.dataframe(formatted[["Rank","Ticker","Weight","Score"]], hide_index=True, use_container_width=True)

        with col_b:
            st.markdown("#### Most Frequently Held Tickers")
            counts = holdings_df["ticker"].value_counts().head(12).reset_index()
            counts.columns = ["Ticker","Selections"]
            fig_bar = px.bar(counts, x="Selections", y="Ticker", orientation="h",
                color="Selections", color_continuous_scale="Viridis", template="plotly_dark")
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=380, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_bar, use_container_width=True)

# ──── TAB 6: Factor Profile ────
with t6:
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("#### Factor Model Allocation (Radar)")
        fig_radar = go.Figure()
        cats = ["Momentum", "Low Volatility", "Value Proxy"]
        fig_radar.add_trace(go.Scatterpolar(
            r=[w_mom, w_vol, w_val, w_mom], theta=cats + [cats[0]],
            fill="toself", fillcolor="rgba(0,212,255,.2)",
            line=dict(color="#00D2FF", width=2.5), name="Current Weights"))
        fig_radar.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(bgcolor="rgba(15,23,42,.6)",
                radialaxis=dict(visible=True, range=[0,1], gridcolor="rgba(255,255,255,.1)"),
                angularaxis=dict(gridcolor="rgba(255,255,255,.1)")),
            height=360, margin=dict(l=30,r=30,t=30,b=30))
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_r2:
        st.markdown("#### Cross-Factor Correlation")
        valid_d = f_mom.dropna().index.intersection(f_vol.dropna().index).intersection(f_val.dropna().index)
        if len(valid_d) > 0:
            ld = valid_d[-1]
            c_df = pd.concat([f_mom.loc[ld], f_vol.loc[ld], f_val.loc[ld]], axis=1)
            c_df.columns = ["Momentum","Low Volatility","Value"]
            corr_m = c_df.corr()
            fig_c = px.imshow(corr_m, text_auto=".2f", color_continuous_scale="Plasma", template="plotly_dark")
            fig_c.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=360, margin=dict(l=20,r=20,t=20,b=20))
            st.plotly_chart(fig_c, use_container_width=True)

# ──── TAB 7: Risk Statistics ────
with t7:
    st.markdown("#### Institutional Risk & Return Statistics")
    rows_m = []
    for k in strat_m:
        v_s, v_b = strat_m[k], bmk_m[k]
        pct_fmt = k in ["Total Return","CAGR","Max Drawdown","Volatility","Win Rate"]
        rows_m.append({
            "Metric":           k,
            "Strategy":         f"{v_s*100:+.2f}%" if pct_fmt else f"{v_s:.3f}",
            "Benchmark (EW)":   f"{v_b*100:+.2f}%" if pct_fmt else f"{v_b:.3f}",
            "Δ vs Benchmark":   f"{(v_s-v_b)*100:+.2f}%" if pct_fmt else f"{v_s-v_b:+.3f}",
        })
    st.dataframe(pd.DataFrame(rows_m), hide_index=True, use_container_width=True)

    st.markdown("---")
    dl1, dl2 = st.columns(2)
    with dl1:
        exp_df = pd.DataFrame({"Strategy": eq_curve, "Benchmark": bmk_curve, "Strat_DD": strat_dd, "Bmk_DD": bmk_dd})
        st.download_button("📥 Export Equity Curve & Drawdown (CSV)",
            data=exp_df.to_csv().encode("utf-8"), file_name="quantiq_equity_curve.csv", mime="text/csv")
    with dl2:
        if not holdings_df.empty:
            st.download_button("📥 Export Full Holdings Log (CSV)",
                data=holdings_df.to_csv(index=False).encode("utf-8"),
                file_name="quantiq_holdings_log.csv", mime="text/csv")
