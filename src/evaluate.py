"""evaluation metrics for a regression forecast."""
import numpy as np


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred):
    # guard against zeros AND tiny denominators (was returning huge values
    # when y_true had a value very near zero)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-3
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def naive_forecast(y_true):
    """yesterday's value as today's prediction. shifted by one."""
    return np.concatenate([[y_true[0]], y_true[:-1]])
