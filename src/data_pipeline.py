"""
data_pipeline.py
-----------------
Fetches and caches OHLCV price data + fundamentals for the configured
stock universe. Prices are cached as parquet (fast, typed); fundamentals
as a simple CSV snapshot since free sources for NSE historical
fundamentals are limited.

Usage:
    from src.data_pipeline import load_universe, fetch_price_history

    tickers = load_universe()
    prices = fetch_price_history(tickers, start="2015-01-01")
"""

import os
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
UNIVERSE_FILE = BASE_DIR / "data" / "nifty50_tickers.csv"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def load_universe(path: Path = UNIVERSE_FILE) -> list[str]:
    """Load the ticker universe from the configured CSV."""
    df = pd.read_csv(path)
    return df["symbol"].tolist()


def _cache_path(ticker: str) -> Path:
    safe_name = ticker.replace(".", "_")
    return RAW_DIR / f"{safe_name}.parquet"


def fetch_price_history(
    tickers: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    force_refresh: bool = False,
    sleep_between_calls: float = 0.3,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV for each ticker, using local parquet cache when
    available. Returns a long-format DataFrame:
    columns = [date, ticker, open, high, low, close, volume]

    force_refresh=True re-downloads even if a cache file exists (use
    this periodically to pick up new trading days).
    """
    frames = []

    for ticker in tickers:
        cache_file = _cache_path(ticker)

        if cache_file.exists() and not force_refresh:
            df = pd.read_parquet(cache_file)
        else:
            df = _download_single(ticker, start, end)
            if df is not None and not df.empty:
                df.to_parquet(cache_file)
            elif cache_file.exists():
                print(f"[info] using cached data for {ticker} due to download error")
                df = pd.read_parquet(cache_file)
            time.sleep(sleep_between_calls)  # be polite to the API

        if df is not None and not df.empty:
            df = df.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df["ticker"] = ticker
            frames.append(df)
        else:
            print(f"[warn] no data returned for {ticker}")

    if not frames:
        raise RuntimeError("No price data fetched for any ticker in universe.")

    combined = pd.concat(frames, ignore_index=False)
    combined = combined.reset_index().rename(columns={"Date": "date"})
    combined.columns = [str(c).lower() for c in combined.columns]
    return combined.sort_values(["ticker", "date"]).reset_index(drop=True)


def _download_single(ticker: str, start: str, end: str | None) -> pd.DataFrame | None:
    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        print(f"[error] failed to download {ticker}: {e}")
        return None


def refresh_all(start: str = "2015-01-01") -> pd.DataFrame:
    """Convenience entrypoint: refresh the full configured universe."""
    tickers = load_universe()
    return fetch_price_history(tickers, start=start, force_refresh=True)


if __name__ == "__main__":
    # Quick manual test: fetch a couple of tickers to verify pipeline works
    sample = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]
    data = fetch_price_history(sample, start="2020-01-01")
    print(data.head())
    print(f"\nRows: {len(data)}, tickers: {data['ticker'].nunique()}")
