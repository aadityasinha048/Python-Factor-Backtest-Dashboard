"""
metrics.py
----------
Performance metrics computed from an equity curve or returns series.

Functions implemented:
    - cagr(equity_curve) -> float
    - sharpe_ratio(returns, rf=0.0) -> float
    - sortino_ratio(returns, rf=0.0) -> float
    - max_drawdown(equity_curve) -> float
    - annualized_volatility(returns) -> float
    - win_rate(returns) -> float
    - calmar_ratio(equity_curve) -> float
    - compute_all_metrics(equity_curve, rf=0.0) -> dict
"""

import numpy as np
import pandas as pd


def cagr(equity_curve: pd.Series, periods_per_year: int = 252) -> float:
    """Compound Annual Growth Rate."""
    if len(equity_curve) < 2 or equity_curve.iloc[0] <= 0:
        return 0.0
    n_periods = len(equity_curve)
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0]
    years = n_periods / periods_per_year
    if years <= 0:
        return 0.0
    return float(total_return ** (1 / years) - 1)


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (returned as a negative or zero float)."""
    if len(equity_curve) == 0:
        return 0.0
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return float(drawdown.min())


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized standard deviation of returns."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 2:
        return 0.0
    return float(clean_rets.std() * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualized Sharpe Ratio using daily excess returns."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 2:
        return 0.0
    rf_daily = rf / periods_per_year
    excess = clean_rets - rf_daily
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float((excess.mean() / std) * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualized Sortino Ratio focusing on downside volatility."""
    clean_rets = returns.dropna()
    if len(clean_rets) < 2:
        return 0.0
    rf_daily = rf / periods_per_year
    excess = clean_rets - rf_daily
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std == 0 or np.isnan(downside_std):
        return 0.0
    return float((excess.mean() / downside_std) * np.sqrt(periods_per_year))


def win_rate(returns: pd.Series) -> float:
    """Percentage of positive daily return periods."""
    clean_rets = returns.dropna()
    if len(clean_rets) == 0:
        return 0.0
    return float((clean_rets > 0).sum() / len(clean_rets))


def calmar_ratio(equity_curve: pd.Series, periods_per_year: int = 252) -> float:
    """CAGR divided by absolute Max Drawdown."""
    c = cagr(equity_curve, periods_per_year)
    mdd = abs(max_drawdown(equity_curve))
    if mdd == 0:
        return 0.0
    return float(c / mdd)


def compute_all_metrics(equity_curve: pd.Series, rf: float = 0.0) -> dict[str, float]:
    """Compute summary metric dictionary from an equity curve."""
    returns = equity_curve.pct_change().dropna()
    tot_ret = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0) if len(equity_curve) > 0 else 0.0

    return {
        "Total Return": tot_ret,
        "CAGR": cagr(equity_curve),
        "Sharpe Ratio": sharpe_ratio(returns, rf=rf),
        "Sortino Ratio": sortino_ratio(returns, rf=rf),
        "Max Drawdown": max_drawdown(equity_curve),
        "Volatility": annualized_volatility(returns),
        "Win Rate": win_rate(returns),
        "Calmar Ratio": calmar_ratio(equity_curve),
    }
