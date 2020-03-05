"""data fetching for OHLCV using yfinance.

Caches each ticker on disk so repeated runs are not hammering yahoo.
"""
import os
import logging

import pandas as pd
import yfinance as yf


log = logging.getLogger(__name__)


def fetch_ticker(ticker, start, end, cache_dir="data/raw"):
    """Download OHLCV for a single ticker, cache as csv."""
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir)

    fname = "{0}_{1}_{2}.csv".format(ticker, start, end)
    path = os.path.join(cache_dir, fname)

    if os.path.isfile(path):
        log.info("loading %s from cache", ticker)
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        return df

    log.info("downloading %s from yfinance", ticker)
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
