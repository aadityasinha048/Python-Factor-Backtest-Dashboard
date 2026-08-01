# Factor Backtest Dashboard

A Python + Streamlit dashboard for backtesting factor investing strategies
on Indian equities (NSE), starting with the Nifty 50 universe.

## Status: Complete

- [x] Project structure
- [x] Data pipeline (price fetch + parquet cache)
- [x] Factor computation (momentum 12-1, low-vol, value proxy)
- [x] Backtest engine (periodic rebalancing + txn costs)
- [x] Streamlit dashboard (interactive Plotly charts & factor controls)
- [ ] Deploy to Streamlit Community Cloud

## Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Fetching data

```bash
python -m src.data_pipeline
```

This downloads and caches OHLCV data for a small sample of tickers to
verify the pipeline works. Use `refresh_all()` to fetch the full
configured universe (`data/nifty50_tickers.csv`).

## Methodology notes (important for credibility)

- **Lookahead bias**: fundamentals are only usable from their public
  release date onward — quarterly results typically lag the quarter
  end by 30-45 days. The pipeline is designed to respect this once
  fundamentals are wired in (Phase 2).
- **Survivorship bias**: the ticker universe is the *current* Nifty 50
  list, not the historical constituents at each point in time. This is
  a known simplification for a portfolio project, called out here
  rather than hidden.
- **Overfitting**: factor weights should not be tuned to maximize
  backtest Sharpe ratio on the same data used to evaluate it. Prefer a
  fixed, reasoned set of weights (or a train/test split) over grid
  search.

## Project structure

```
factor-backtest-dashboard/
├── data/
│   ├── raw/              # cached OHLCV parquet files (gitignored)
│   ├── processed/        # factor scores per date
│   └── nifty50_tickers.csv
├── src/
│   ├── data_pipeline.py  # fetch + cache
│   ├── factors.py        # factor computation functions
│   ├── backtest.py       # vectorbt-based engine
│   └── metrics.py        # Sharpe, CAGR, drawdown etc.
├── app.py                # Streamlit entrypoint
└── requirements.txt
```
