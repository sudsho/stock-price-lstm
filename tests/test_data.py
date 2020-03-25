"""tests for the data fetch + cache layer.

We don't hit yfinance in CI -- mock it.
"""
import os
import tempfile

import pandas as pd
import numpy as np

from src import data as data_mod


def _fake_df():
    idx = pd.date_range("2019-01-01", periods=10)
    return pd.DataFrame({
        "Open": np.arange(10),
        "High": np.arange(10) + 1,
        "Low": np.arange(10) - 1,
        "Close": np.arange(10) + 0.5,
        "Volume": np.arange(10) * 100,
    }, index=pd.Index(idx, name="Date"))


def test_cache_round_trip(tmp_path, monkeypatch):
    fake = _fake_df()

    def fake_download(ticker, start, end, progress=False):
        return fake

    monkeypatch.setattr(data_mod.yf, "download", fake_download)

    df1 = data_mod.fetch_ticker("FAKE", "2019-01-01", "2019-01-10",
                                cache_dir=str(tmp_path))
    # second call should pull from disk -- patch download to fail to confirm
    def boom(*a, **k):
        raise RuntimeError("should have used cache")
    monkeypatch.setattr(data_mod.yf, "download", boom)

    df2 = data_mod.fetch_ticker("FAKE", "2019-01-01", "2019-01-10",
                                cache_dir=str(tmp_path))
    assert (df1["Close"].values == df2["Close"].values).all()
