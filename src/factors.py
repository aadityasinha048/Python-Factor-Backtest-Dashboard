"""
factors.py
----------
Factor computation functions. Each function takes a wide-format price panel
and returns a per-stock, per-date score.

Factors implemented:
    - momentum_12_1(prices): 12-month return skipping most recent month (21d to 252d)
    - low_volatility(prices): Inverse trailing 6-month realized volatility (126d)
    - value_proxy(prices): Discount from 52-week high (1 - Close / 52w_High)
    - zscore_cross_sectional(factor_df): Row-wise z-score across tickers
    - combine_factors(factor_dict, weights): Weighted sum of z-scored factors
"""

import numpy as np
import pandas as pd


def pivot_prices(df: pd.DataFrame, col: str = "close") -> pd.DataFrame:
    """
    Convert long-format DataFrame (date, ticker, open, high, low, close, volume)
    to wide DataFrame (index=date, columns=ticker, values=col).
    """
    pivoted = df.pivot(index="date", columns="ticker", values=col)
    pivoted.index = pd.to_datetime(pivoted.index)
    return pivoted.sort_index()


def momentum_12_1(prices: pd.DataFrame, lookback: int = 252, skip_recent: int = 21) -> pd.DataFrame:
    """
    12-1 Month Momentum: 12-month return skipping the most recent 1 month (21 trading days),
    to avoid short-term price reversal contamination.
    """
    p_past = prices.shift(skip_recent)
    p_base = prices.shift(lookback)
    mom = (p_past / p_base) - 1.0
    return mom


def low_volatility(prices: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """
    Low Volatility: Inverse realized daily volatility over a trailing window (default 6 months = 126 days).
    Higher values represent lower volatility (safer stocks).
    """
    daily_returns = prices.pct_change()
    realized_vol = daily_returns.rolling(window=window).std() * np.sqrt(252)
    # Avoid division by zero
    realized_vol = realized_vol.replace(0, np.nan)
    inv_vol = 1.0 / realized_vol
    return inv_vol


def value_proxy(prices: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """
    Value Proxy: Discount from 52-week peak (1 - Close / 52w_High).
    Higher values indicate stock trading at a deeper relative discount (value/reversion potential).
    """
    rolling_high = prices.rolling(window=window).max()
    discount = 1.0 - (prices / rolling_high)
    return discount


def zscore_cross_sectional(factor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score each row (date) across tickers so factors are standardized (mean=0, std=1)
    and combinable.
    """
    mean = factor_df.mean(axis=1)
    std = factor_df.std(axis=1).replace(0, np.nan)
    return factor_df.sub(mean, axis=0).div(std, axis=0)


def combine_factors(factor_dict: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """
    Combine multiple factor DataFrames using provided weights.
    Each factor is z-scored cross-sectionally before weighting.
    The resulting composite score is z-scored cross-sectionally again.
    """
    composite = None
    total_weight = 0.0

    for f_name, raw_df in factor_dict.items():
        w = weights.get(f_name, 0.0)
        if w <= 0:
            continue

        z_df = zscore_cross_sectional(raw_df)
        if composite is None:
            composite = z_df * w
        else:
            composite = composite.add(z_df * w, fill_value=0)
        total_weight += w

    if composite is None or total_weight == 0:
        raise ValueError("At least one factor must have a positive weight.")

    composite = composite / total_weight
    return zscore_cross_sectional(composite)
