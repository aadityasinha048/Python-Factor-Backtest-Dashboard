"""
app.py
------
Ultra-Premium Streamlit Factor Backtest Dashboard for Indian Equities (Nifty Universe).
Featuring Glassmorphism UI, Custom CSS Animations, Plotly Visualizations & Institutional Analytics.

Run locally:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.backtest import run_backtest
from src.data_pipeline import fetch_price_history, load_universe
from src.factors import (
    combine_factors,
    low_volatility,
    momentum_12_1,
    pivot_prices,
    value_proxy,
)

# --- Page Configuration ---
st.set_page_config(
    page_title="QUANTIQ // Factor Backtest Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Modern Custom CSS & Glassmorphism Aesthetics ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(15, 23, 42, 0.98) 0%, rgba(7, 10, 19, 1) 100%);
    }

    /* Pulse status animation */
    .pulse-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background-color: #00F5A0;
        box-shadow: 0 0 0 0 rgba(0, 245, 160, 0.7);
        animation: pulse 1.8s infinite;
        margin-right: 8px;
    }

    @keyframes pulse {
        0% {
            transform: scale(0.95);
            box-shadow: 0 0 0 0 rgba(0, 245, 160, 0.7);
        }
        70% {
            transform: scale(1);
            box-shadow: 0 0 0 10px rgba(0, 245, 160, 0);
        }
        100% {
            transform: scale(0.95);
            box-shadow: 0 0 0 0 rgba(0, 245, 160, 0);
        }
    }

    .badge-live {
        background: rgba(0, 245, 160, 0.12);
        border: 1px solid rgba(0, 245, 160, 0.3);
        color: #00F5A0;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        display: inline-flex;
        align-items: center;
    }

    /* Gradient Title */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FFFFFF 0%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: #64748B;
        font-size: 1.0rem;
        font-weight: 500;
        margin-bottom: 1.5rem;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(18, 24, 38, 0.65);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }

    .glass-card:hover {
        border-color: rgba(0, 212, 255, 0.25);
        transform: translateY(-3px);
        box-shadow: 0 15px 35px -10px rgba(0, 212, 255, 0.15);
    }

    .metric-label {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .metric-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 6px 0;
    }

    .trend-pill-pos {
        background: rgba(0, 245, 160, 0.15);
        color: #00F5A0;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .trend-pill-neg {
        background: rgba(255, 75, 75, 0.15);
        color: #FF5252;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #E2E8F0;
        margin: 1.8rem 0 1.0rem 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background: rgba(11, 15, 25, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 44px;
        white-space: pre;
        background-color: rgba(30, 41, 59, 0.5);
        border-radius: 10px;
        color: #94A3B8;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 0px 20px;
        transition: all 0.2s ease;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 210, 255, 0.2) 0%, rgba(58, 123, 213, 0.2) 100%) !important;
        border: 1px solid #00D2FF !important;
        color: #00D2FF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Fetching market price data...")
def load_price_data(tickers: list[str], start_date: str) -> pd.DataFrame:
    df_long = fetch_price_history(tickers, start=start_date)
    wide_prices = pivot_prices(df_long, col="close")
    return wide_prices


def compute_monthly_returns_heatmap(equity_curve: pd.Series) -> pd.DataFrame:
    """Compute year-by-month return matrix from equity curve."""
    daily_rets = equity_curve.pct_change().dropna()
    monthly = (1.0 + daily_rets).groupby([daily_rets.index.year, daily_rets.index.month]).prod() - 1.0
    monthly_df = monthly.unstack(level=1) * 100.0
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_df.columns = [month_names[m - 1] for m in monthly_df.columns]
    return monthly_df.round(2)


# --- Sidebar Setup ---
st.sidebar.markdown(
    "<h2 style='color:#F8FAFC; font-weight:800; margin-bottom:0;'>QUANTIQ // LAB</h2>"
    "<p style='color:#64748B; font-size:0.82rem;'>FACTOR BACKTEST STUDIO</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

st.sidebar.markdown("### 1️⃣ Market Scope & Setup")
start_year = st.sidebar.selectbox("Historical Start Year", [2018, 2019, 2020, 2021, 2022], index=2)
start_date = f"{start_year}-01-01"

universe_all = load_universe()
universe_size = st.sidebar.slider(
    "Nifty Universe Tickers", min_value=10, max_value=len(universe_all), value=min(50, len(universe_all)), step=5
)
selected_universe = universe_all[:universe_size]

if st.sidebar.button("⚡ Force Refresh Market Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")

st.sidebar.markdown("### 2️⃣ Multi-Factor Model Weights")
st.sidebar.caption("Fine-tune cross-sectional factor weights to engineer your alpha vector.")

w_mom = st.sidebar.slider("🚀 Momentum (12-1M Return)", 0.0, 1.0, 0.40, 0.05)
w_vol = st.sidebar.slider("🛡️ Low Volatility (6M Inv-Vol)", 0.0, 1.0, 0.30, 0.05)
w_val = st.sidebar.slider("💎 Value Proxy (52W Peak Discount)", 0.0, 1.0, 0.30, 0.05)

sum_w = w_mom + w_vol + w_val
if sum_w == 0:
    st.sidebar.error("⚠️ At least one factor must have a weight > 0.")
    st.stop()

st.sidebar.markdown("---")

st.sidebar.markdown("### 3️⃣ Execution Rules")
rebal_choice = st.sidebar.selectbox("Rebalance Frequency", ["Monthly", "Quarterly"], index=0)
rebal_freq = "M" if rebal_choice == "Monthly" else "Q"

top_pct_label = st.sidebar.selectbox(
    "Portfolio Size (Top Cutoff)", ["Top 10%", "Top 20%", "Top 30%", "Top 40%"], index=1
)
top_pct_map = {"Top 10%": 0.10, "Top 20%": 0.20, "Top 30%": 0.30, "Top 40%": 0.40}
top_pct = top_pct_map[top_pct_label]

txn_cost_bps = st.sidebar.slider("Transaction Fee & Slippage (bps)", 0, 50, 10, 5)


# --- Load & Calculate ---
try:
    prices = load_price_data(selected_universe, start_date)
except Exception as e:
    st.error(f"Error loading price dataset: {e}")
    st.stop()

if prices.empty or len(prices) < 50:
    st.warning("Insufficient data available for specified parameters.")
    st.stop()

# Compute Factors
f_mom = momentum_12_1(prices)
f_vol = low_volatility(prices)
f_val = value_proxy(prices)

factor_dict = {"momentum": f_mom, "low_vol": f_vol, "value": f_val}
weight_dict = {"momentum": w_mom, "low_vol": w_vol, "value": w_val}
composite_score = combine_factors(factor_dict, weight_dict)

# Run Backtest
bt = run_backtest(
    prices=prices,
    factor_scores=composite_score,
    rebalance_freq=rebal_freq,
    top_pct=top_pct,
    txn_cost_bps=float(txn_cost_bps),
)

strat_m = bt["strategy_metrics"]
bmk_m = bt["benchmark_metrics"]
eq_curve = bt["equity_curve"]
bmk_curve = bt["benchmark_curve"]
strat_dd = bt["strategy_drawdown"]
bmk_dd = bt["benchmark_drawdown"]
holdings_df = bt["holdings_df"]


# --- Dashboard Layout ---
h_left, h_right = st.columns([3, 1])

with h_left:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
            <span class="badge-live"><span class="pulse-dot"></span>ENGINE ACTIVE</span>
            <span style="color:#64748B; font-weight:600; font-size:0.85rem;">INDIAN EQUITIES // NIFTY UNIVERSE</span>
        </div>
        <div class="hero-title">Quantitative Multi-Factor Backtest</div>
        <div class="hero-subtitle">Systematic Portfolio Simulation & Risk-Adjusted Performance Engine</div>
        """,
        unsafe_allow_html=True,
    )

with h_right:
    st.markdown(
        f"""
        <div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.08); padding: 14px 18px; border-radius: 12px; text-align: right;">
            <div style="color: #64748B; font-size: 0.78rem; font-weight: 700; text-transform: uppercase;">Active Universe</div>
            <div style="color: #00D2FF; font-size: 1.4rem; font-weight: 800;">{len(prices.columns)} Tickers</div>
            <div style="color: #94A3B8; font-size: 0.78rem;">{prices.index[0].strftime('%b %Y')} → {prices.index[-1].strftime('%b %Y')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- KPI Cards Row ---
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

cagr_diff = (strat_m['CAGR'] - bmk_m['CAGR']) * 100
sharpe_diff = strat_m['Sharpe Ratio'] - bmk_m['Sharpe Ratio']
mdd_diff = (strat_m['Max Drawdown'] - bmk_m['Max Drawdown']) * 100

def kpi_card(title, val_str, sub_str, is_pos=True):
    pill_class = "trend-pill-pos" if is_pos else "trend-pill-neg"
    return f"""
    <div class="glass-card">
        <div class="metric-label">{title}</div>
        <div class="metric-val">{val_str}</div>
        <div><span class="{pill_class}">{sub_str}</span></div>
    </div>
    """

kpi1.markdown(kpi_card("Strategy CAGR", f"{strat_m['CAGR']*100:.2f}%", f"{cagr_diff:+.2f}% vs Bmk", cagr_diff >= 0), unsafe_allow_html=True)
kpi2.markdown(kpi_card("Sharpe Ratio", f"{strat_m['Sharpe Ratio']:.2f}", f"{sharpe_diff:+.2f} vs Bmk", sharpe_diff >= 0), unsafe_allow_html=True)
kpi3.markdown(kpi_card("Max Drawdown", f"{strat_m['Max Drawdown']*100:.2f}%", f"{mdd_diff:+.2f}% vs Bmk", mdd_diff >= 0), unsafe_allow_html=True)
kpi4.markdown(kpi_card("Sortino Ratio", f"{strat_m['Sortino Ratio']:.2f}", "Downside Risk-Adj", strat_m['Sortino Ratio'] > 1.0), unsafe_allow_html=True)
kpi5.markdown(kpi_card("Daily Win Rate", f"{strat_m['Win Rate']*100:.1f}%", "Positive Days", strat_m['Win Rate'] > 0.5), unsafe_allow_html=True)


# --- Primary Charts Section ---
st.markdown("<div class='section-title'>📈 Performance & Growth Trajectory</div>", unsafe_allow_html=True)

fig_perf = go.Figure()

# Strategy Line with Glowing Fill
fig_perf.add_trace(
    go.Scatter(
        x=eq_curve.index,
        y=eq_curve.values,
        mode="lines",
        name="Multi-Factor Strategy",
        line=dict(color="#00F5A0", width=2.8),
        fill="tozeroy",
        fillcolor="rgba(0, 245, 160, 0.06)",
        hovertemplate="<b>Strategy</b>: %{y:.3f}x<br><extra></extra>",
    )
)

# Benchmark Line
fig_perf.add_trace(
    go.Scatter(
        x=bmk_curve.index,
        y=bmk_curve.values,
        mode="lines",
        name="Benchmark (Nifty EW)",
        line=dict(color="#00D2FF", width=2.0, dash="dash"),
        hovertemplate="<b>Benchmark</b>: %{y:.3f}x<br><extra></extra>",
    )
)

fig_perf.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 23, 42, 0.6)",
    height=440,
    margin=dict(l=15, r=15, t=30, b=15),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(size=12, color="#E2E8F0"),
        bgcolor="rgba(0,0,0,0)",
    ),
    hovermode="x unified",
    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title=""),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title="Portfolio Multiplier ($1.00 base)"),
)

st.plotly_chart(fig_perf, use_container_width=True)

# Underwater Drawdown Sub-chart
st.markdown("<div class='section-title'>🔻 Risk & Underwater Drawdown Analysis</div>", unsafe_allow_html=True)

fig_dd = go.Figure()

fig_dd.add_trace(
    go.Scatter(
        x=strat_dd.index,
        y=strat_dd.values * 100,
        mode="lines",
        name="Strategy Drawdown",
        fill="tozeroy",
        fillcolor="rgba(255, 82, 82, 0.18)",
        line=dict(color="#FF5252", width=1.8),
        hovertemplate="<b>Strategy DD</b>: %{y:.2f}%<extra></extra>",
    )
)

fig_dd.add_trace(
    go.Scatter(
        x=bmk_dd.index,
        y=bmk_dd.values * 100,
        mode="lines",
        name="Benchmark Drawdown",
        line=dict(color="#64748B", width=1.4, dash="dot"),
        hovertemplate="<b>Bmk DD</b>: %{y:.2f}%<extra></extra>",
    )
)

fig_dd.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 23, 42, 0.6)",
    height=240,
    margin=dict(l=15, r=15, t=20, b=15),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified",
    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title="Drawdown (%)"),
)

st.plotly_chart(fig_dd, use_container_width=True)


# --- Tabbed Analytics Section ---
t1, t2, t3, t4 = st.tabs([
    "🗓️ Monthly Returns Heatmap",
    "💼 Holdings & Allocation Flow",
    "⚡ Factor Radar Profile",
    "📊 Institutional Risk Metrics"
])

with t1:
    st.markdown("#### Monthly Return Distribution (%)")
    monthly_df = compute_monthly_returns_heatmap(eq_curve)

    fig_heat = px.imshow(
        monthly_df,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=[[0, "#FF3366"], [0.5, "#1E293B"], [1, "#00F5A0"]],
        color_continuous_midpoint=0,
        template="plotly_dark",
    )
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(title="Month"),
        yaxis=dict(title="Year"),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with t2:
    if not holdings_df.empty:
        col_a, col_b = st.columns([1, 1])

        with col_a:
            latest_dt = holdings_df["date"].max()
            latest_pos = holdings_df[holdings_df["date"] == latest_dt].sort_values("rank")
            st.markdown(f"#### Active Holdings (As of {latest_dt.strftime('%d %b %Y')})")
            
            # Formatted Display Table
            formatted_pos = latest_pos.copy()
            formatted_pos["weight"] = (formatted_pos["weight"] * 100).map("{:.2f}%".format)
            formatted_pos["factor_score"] = formatted_pos["factor_score"].map("{:+.3f}".format)
            formatted_pos = formatted_pos.rename(
                columns={"rank": "Rank", "ticker": "Ticker", "weight": "Portfolio Weight", "factor_score": "Composite Score"}
            )
            st.dataframe(formatted_pos[["Rank", "Ticker", "Portfolio Weight", "Composite Score"]], hide_index=True, use_container_width=True)

        with col_b:
            st.markdown("#### Most Frequently Held Tickers")
            counts = holdings_df["ticker"].value_counts().head(10).reset_index()
            counts.columns = ["Ticker", "Selections"]
            fig_bar = px.bar(
                counts,
                x="Selections",
                y="Ticker",
                orientation="h",
                color="Selections",
                color_continuous_scale="Viridis",
                template="plotly_dark",
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

with t3:
    col_rad1, col_rad2 = st.columns([1, 1])

    with col_rad1:
        st.markdown("#### Factor Model Allocation Profile")
        categories = ["Momentum", "Low Volatility", "Value Proxy"]
        weights_list = [w_mom, w_vol, w_val]

        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=weights_list,
                theta=categories,
                fill="toself",
                fillcolor="rgba(0, 212, 255, 0.25)",
                line=dict(color="#00D2FF", width=2),
                name="Factor Weights",
            )
        )
        fig_radar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(15, 23, 42, 0.6)",
                radialaxis=dict(visible=True, range=[0, 1.0], showticklabels=True, gridcolor="rgba(255,255,255,0.1)"),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            ),
            height=340,
            margin=dict(l=30, r=30, t=30, b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_rad2:
        st.markdown("#### Cross-Factor Correlation Matrix")
        valid_dates = f_mom.dropna().index.intersection(f_vol.dropna().index).intersection(f_val.dropna().index)
        if len(valid_dates) > 0:
            last_d = valid_dates[-1]
            c_df = pd.concat([f_mom.loc[last_d], f_vol.loc[last_d], f_val.loc[last_d]], axis=1)
            c_df.columns = ["Momentum", "Low Volatility", "Value"]
            corr_mat = c_df.corr()

            fig_c = px.imshow(
                corr_mat,
                text_auto=".2f",
                color_continuous_scale="Plasma",
                template="plotly_dark",
            )
            fig_c.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_c, use_container_width=True)

with t4:
    st.markdown("#### Institutional Risk & Return Statistics")
    
    metrics_combined = []
    for k in strat_m.keys():
        v_s = strat_m[k]
        v_b = bmk_m[k]
        if k in ["Total Return", "CAGR", "Max Drawdown", "Volatility", "Win Rate"]:
            str_s = f"{v_s*100:+.2f}%"
            str_b = f"{v_b*100:+.2f}%"
        else:
            str_s = f"{v_s:.2f}"
            str_b = f"{v_b:.2f}"
        
        metrics_combined.append({"Metric": k, "Strategy": str_s, "Benchmark (Nifty EW)": str_b})
    
    df_metrics_tbl = pd.DataFrame(metrics_combined)
    st.dataframe(df_metrics_tbl, use_container_width=True, hide_index=True)

    st.markdown("---")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        exp_df = pd.DataFrame({"Strategy_Equity": eq_curve, "Benchmark_Equity": bmk_curve})
        st.download_button(
            "📥 Export Equity Curve Data (CSV)",
            data=exp_df.to_csv().encode("utf-8"),
            file_name="quant_factor_equity_curve.csv",
            mime="text/csv",
        )
    with exp_col2:
        if not holdings_df.empty:
            st.download_button(
                "📥 Export Complete Holdings Log (CSV)",
                data=holdings_df.to_csv(index=False).encode("utf-8"),
                file_name="quant_factor_holdings_log.csv",
                mime="text/csv",
            )
