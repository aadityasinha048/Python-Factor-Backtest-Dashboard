"""
backtest.py
-----------
Portfolio rebalancing simulation and backtest engine.

Interface:
    run_backtest(
        prices: pd.DataFrame,          # wide, index=date, columns=ticker
        factor_scores: pd.DataFrame,   # wide, combined z-score
        rebalance_freq: str = "M",     # "M" monthly, "Q" quarterly
        top_pct: float = 0.2,          # top percentile (e.g. 0.2 = top 20%)
        txn_cost_bps: float = 10,      # transaction cost in basis points (10 bps = 0.10%)
    ) -> dict
"""

import numpy as np
import pandas as pd

from src.metrics import compute_all_metrics


def _get_rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> list[pd.Timestamp]:
    """Find the last trading day of each period (month or quarter)."""
    df_dates = pd.DataFrame({"date": index})
    freq_upper = freq.upper()

    if freq_upper in ["M", "ME", "MONTHLY"]:
        grouped = df_dates.groupby([index.year, index.month])
    elif freq_upper in ["Q", "QE", "QUARTERLY"]:
        grouped = df_dates.groupby([index.year, index.quarter])
    else:
        # Default to monthly
        grouped = df_dates.groupby([index.year, index.month])

    rebal_dates = grouped["date"].last().tolist()
    return rebal_dates


def run_backtest(
    prices: pd.DataFrame,
    factor_scores: pd.DataFrame,
    rebalance_freq: str = "M",
    top_pct: float = 0.2,
    txn_cost_bps: float = 10.0,
) -> dict:
    """
    Simulates a factor-based long portfolio with periodic rebalancing.
    """
    # Ensure inputs align on dates and tickers
    common_dates = prices.index.intersection(factor_scores.index).sort_values()
    common_tickers = prices.columns.intersection(factor_scores.columns)

    if len(common_dates) < 20:
        raise ValueError("Insufficient overlapping price and factor data for backtest.")

    prices = prices.loc[common_dates, common_tickers]
    factor_scores = factor_scores.loc[common_dates, common_tickers]

    # Daily asset returns
    asset_returns = prices.pct_change().fillna(0.0)

    # Rebalance schedule
    rebal_dates = set(_get_rebalance_dates(common_dates, freq=rebalance_freq))

    # Weight tracking
    n_tickers = len(common_tickers)
    current_weights = pd.Series(0.0, index=common_tickers)
    weights_history = []
    holdings_records = []

    # Daily portfolio returns & transaction costs
    strategy_returns = pd.Series(0.0, index=common_dates)
    txn_cost_pct = txn_cost_bps / 10000.0

    for i, date in enumerate(common_dates):
        if i == 0:
            weights_history.append(current_weights.copy())
            continue

        # Check if today is a rebalance date
        if date in rebal_dates or i == 1:
            scores_today = factor_scores.loc[date].dropna()
            valid_tickers = scores_today.index[prices.loc[date, scores_today.index].notna()]

            if len(valid_tickers) > 0:
                ranked = scores_today.loc[valid_tickers].sort_values(ascending=False)
                k = max(1, int(np.ceil(len(ranked) * top_pct)))
                selected = ranked.iloc[:k]

                new_weights = pd.Series(0.0, index=common_tickers)
                new_weights.loc[selected.index] = 1.0 / k

                # Calculate turnover and cost
                turnover = (new_weights - current_weights).abs().sum()
                cost = turnover * txn_cost_pct

                # Log holdings
                for rank_idx, (tk, sc) in enumerate(selected.items(), 1):
                    holdings_records.append(
                        {
                            "date": date,
                            "ticker": tk,
                            "rank": rank_idx,
                            "factor_score": sc,
                            "weight": 1.0 / k,
                        }
                    )

                current_weights = new_weights
            else:
                cost = 0.0
        else:
            cost = 0.0

        # Calculate daily portfolio return (using previous day's weights)
        daily_asset_rets = asset_returns.loc[date]
        port_ret = (current_weights * daily_asset_rets).sum() - cost
        strategy_returns.loc[date] = port_ret
        weights_history.append(current_weights.copy())

    # Build Strategy Equity Curve
    equity_curve = (1.0 + strategy_returns).cumprod()

    # Benchmark: Equal-Weighted Buy-and-Hold / Daily Rebalanced Universe
    bmk_daily_rets = asset_returns.mean(axis=1)
    benchmark_curve = (1.0 + bmk_daily_rets).cumprod()

    # Compute Metrics
    strat_metrics = compute_all_metrics(equity_curve)
    bmk_metrics = compute_all_metrics(benchmark_curve)

    # Drawdown series
    strat_drawdown = (equity_curve - equity_curve.cummax()) / equity_curve.cummax()
    bmk_drawdown = (benchmark_curve - benchmark_curve.cummax()) / benchmark_curve.cummax()

    holdings_df = pd.DataFrame(holdings_records)

    return {
        "equity_curve": equity_curve,
        "benchmark_curve": benchmark_curve,
        "strategy_drawdown": strat_drawdown,
        "benchmark_drawdown": bmk_drawdown,
        "strategy_metrics": strat_metrics,
        "benchmark_metrics": bmk_metrics,
        "holdings_df": holdings_df,
        "rebalance_dates": sorted(list(rebal_dates)),
    }
