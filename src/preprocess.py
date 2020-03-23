"""sequence windowing + scaling for LSTM input.

Important: the test at module level relied on `make_windows` accepting a
plain list. We now coerce to numpy up front so a DataFrame.values or list
input both work the same.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


def make_windows(arr, window_size, target_idx=3):
    """Slide a window over a 2D array (T, F) and return X, y.

    X has shape (n_windows, window_size, F). y is the next-step value
    of column `target_idx` (default 3 = Close in OHLCV order).
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("expected 2D (T, F) array, got shape {}".format(arr.shape))
    X, y = [], []
    n = arr.shape[0]
    if n <= window_size:
        return np.empty((0, window_size, arr.shape[1])), np.empty(0)
    for i in range(n - window_size):
        X.append(arr[i:i + window_size])
        y.append(arr[i + window_size, target_idx])
    return np.array(X), np.array(y)


def chronological_split(df, train_frac=0.7, val_frac=0.15):
    """Split a dataframe by time (no shuffling) into train/val/test."""
    n = len(df)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    return df.iloc[:n_tr], df.iloc[n_tr:n_tr + n_va], df.iloc[n_tr + n_va:]


def fit_scaler(arr):
    s = StandardScaler()
    s.fit(arr)
    return s


def add_returns(df, col="Close"):
    """add log return as an extra feature."""
    out = df.copy()
    out["log_return"] = np.log(out[col]).diff().fillna(0.0)
    return out
