"""evaluation metrics for a regression forecast."""
import numpy as np


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred):
    # guard against zeros
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def naive_forecast(y_true):
    """yesterday's value as today's prediction. shifted by one."""
    return np.concatenate([[y_true[0]], y_true[:-1]])
