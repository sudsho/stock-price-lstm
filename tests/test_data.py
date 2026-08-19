"""tests for the data fetch + cache layer.

We don't hit yfinance in CI. yfinance is imported lazily inside fetch_ticker,
so we inject a fake `yfinance` module into sys.modules to stand in for it.
"""
import sys
import types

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


def _install_fake_yf(monkeypatch, download):
    fake = types.ModuleType("yfinance")
    fake.download = download
    monkeypatch.setitem(sys.modules, "yfinance", fake)


def test_cache_round_trip(tmp_path, monkeypatch):
    fake = _fake_df()

    def fake_download(ticker, start, end, progress=False):
        return fake

    _install_fake_yf(monkeypatch, fake_download)

    df1 = data_mod.fetch_ticker("FAKE", "2019-01-01", "2019-01-10",
                                cache_dir=str(tmp_path))

    # second call should pull from disk -- swap in a download that fails to confirm
    def boom(*a, **k):
        raise RuntimeError("should have used cache")
    _install_fake_yf(monkeypatch, boom)

    df2 = data_mod.fetch_ticker("FAKE", "2019-01-01", "2019-01-10",
                                cache_dir=str(tmp_path))
    assert (df1["Close"].values == df2["Close"].values).all()


def test_synthetic_prices_offline():
    df = data_mod.synthetic_prices(n=120, seed=1)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 120
    # deterministic for a fixed seed
    df2 = data_mod.synthetic_prices(n=120, seed=1)
    assert (df["Close"].values == df2["Close"].values).all()
    # High is the max, Low is the min of the bar
    assert (df["High"] >= df["Close"]).all()
    assert (df["Low"] <= df["Close"]).all()
