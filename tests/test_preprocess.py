import numpy as np
import pandas as pd

from src.preprocess import make_windows, chronological_split, fit_scaler


def test_make_windows_shape():
    arr = np.arange(50 * 5).reshape(50, 5)
    X, y = make_windows(arr, window_size=10, target_idx=3)
    assert X.shape == (40, 10, 5)
    assert y.shape == (40,)


def test_make_windows_target_alignment():
    arr = np.arange(20 * 5).reshape(20, 5).astype(float)
    X, y = make_windows(arr, window_size=5, target_idx=3)
    # y[i] should equal arr[i+5, 3]
    for i in range(len(y)):
        assert y[i] == arr[i + 5, 3]


def test_chronological_split_proportions():
    df = pd.DataFrame({"x": np.arange(100)})
    tr, va, te = chronological_split(df, train_frac=0.7, val_frac=0.15)
    assert len(tr) == 70
    assert len(va) == 15
    assert len(te) == 15


def test_chronological_split_is_in_order():
    df = pd.DataFrame({"x": np.arange(100)})
    tr, va, te = chronological_split(df)
    assert tr["x"].iloc[-1] < va["x"].iloc[0]
    assert va["x"].iloc[-1] < te["x"].iloc[0]


def test_make_windows_too_short_returns_empty():
    arr = np.zeros((5, 3))
    X, y = make_windows(arr, window_size=10)
    assert len(X) == 0
    assert len(y) == 0


def test_make_windows_rejects_1d():
    import pytest
    with pytest.raises(ValueError):
        make_windows(np.zeros(10), window_size=3)
