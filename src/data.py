"""data fetching for OHLCV.

By default this pulls from yfinance and caches each ticker on disk so repeated
runs are not hammering Yahoo. yfinance is an optional dependency: it is only
imported when an actual download is needed, so the rest of the pipeline (and
the offline smoke, which uses `synthetic_prices`) runs without it installed.
"""
import os
import logging

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def synthetic_prices(n=400, start="2015-01-01", seed=7, start_price=100.0,
                     trend=0.03, vol=1.0):
    """Deterministic offline OHLCV series (trending random walk).

    No network required. Returns a DataFrame indexed by Date with the same
    Open/High/Low/Close/Volume columns yfinance would give us.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=trend, scale=vol, size=n)
    close = start_price + np.cumsum(steps)
    close = np.clip(close, 1.0, None)

    # build a plausible OHLC around the close path
    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close + rng.normal(0.0, vol * 0.3, size=n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, vol * 0.5, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, vol * 0.5, size=n))
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)

    idx = pd.date_range(start, periods=n, freq="B")  # business days
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=pd.Index(idx, name="Date"),
    )
    return df


def fetch_ticker(ticker, start, end, cache_dir="data/raw"):
    """Download OHLCV for a single ticker, cache as csv.

    Reads from the disk cache when present. yfinance is imported lazily so a
    missing yfinance install only matters when a real download is attempted.
    """
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir)

    fname = "{0}_{1}_{2}.csv".format(ticker, start, end)
    path = os.path.join(cache_dir, fname)

    if os.path.isfile(path):
        log.info("loading %s from cache", ticker)
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        return df

    log.info("downloading %s from yfinance", ticker)
    import yfinance as yf  # lazy import: only needed for a live download
    df = yf.download(ticker, start=start, end=end, progress=False)
    df = df.dropna()
    df.to_csv(path)
    return df


def fetch_many(tickers, start, end, cache_dir="data/raw"):
    """Fetch a list of tickers and return a dict {ticker: df}."""
    out = {}
    for t in tickers:
        out[t] = fetch_ticker(t, start, end, cache_dir=cache_dir)
    return out
