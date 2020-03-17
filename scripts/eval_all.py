"""evaluate trained models on the held-out test set, naive baseline included."""
import os
import numpy as np
import pandas as pd

from src.data import fetch_ticker
from src.preprocess import make_windows, chronological_split
from src.predict import load_artifacts
from src.evaluate import mse, mae, mape, naive_forecast
from src.utils import load_config, setup_logging


def evaluate_one(ticker, cfg):
    df = fetch_ticker(ticker, cfg["data"]["start"], cfg["data"]["end"],
                      cache_dir=cfg["data"]["cache_dir"])
    feats = cfg["preprocess"]["feature_cols"]
    df = df[feats]

    train_df, val_df, test_df = chronological_split(
        df,
        train_frac=cfg["preprocess"]["train_frac"],
        val_frac=cfg["preprocess"]["val_frac"],
    )

    model, scaler = load_artifacts(ticker, cfg["paths"]["model_dir"])
    test_arr = scaler.transform(test_df.values)
    w = cfg["preprocess"]["window_size"]
    target_idx = feats.index(cfg["preprocess"]["target_col"])

    X_te, y_te = make_windows(test_arr, w, target_idx=target_idx)

    yhat_scaled = model.predict(X_te).reshape(-1)

    # invert just the target column for both
    dummy = np.zeros((len(yhat_scaled), test_df.shape[1]))
    dummy[:, target_idx] = yhat_scaled
    yhat = scaler.inverse_transform(dummy)[:, target_idx]

    dummy[:, target_idx] = y_te
    y_true = scaler.inverse_transform(dummy)[:, target_idx]

    naive = naive_forecast(y_true)

    return {
        "ticker": ticker,
        "lstm_mse": mse(y_true, yhat),
        "lstm_mae": mae(y_true, yhat),
        "lstm_mape": mape(y_true, yhat),
        "naive_mse": mse(y_true, naive),
        "naive_mae": mae(y_true, naive),
        "naive_mape": mape(y_true, naive),
    }


def main():
    setup_logging()
    cfg = load_config()
    rows = [evaluate_one(t, cfg) for t in cfg["data"]["tickers"]]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
