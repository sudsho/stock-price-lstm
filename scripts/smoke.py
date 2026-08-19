"""Offline smoke test for stock-price-lstm.

Runs the whole pipeline end to end with NO network:
  1. build a deterministic synthetic OHLCV price series (random walk + trend),
  2. chronological split + scale-on-train + 60-day-ish windows,
  3. train a tiny PyTorch LSTM for a few steps (loss should trend down),
  4. forecast the next-day close and print predicted vs actual,
  5. score MSE / MAE / MAPE against the naive baseline.

No yfinance, no TensorFlow, no downloads. Fast enough for CI.

    python scripts/smoke.py
"""
import os
import sys
import logging

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import synthetic_prices
from src.preprocess import make_windows, chronological_split, fit_scaler
from src.model import build_model, save_model, load_model
from src.predict import predict_next
from src.evaluate import mse, mae, mape, naive_forecast


def main():
    logging.basicConfig(level=logging.WARNING)
    torch.manual_seed(0)
    np.random.seed(0)

    feats = ["Open", "High", "Low", "Close", "Volume"]
    target_idx = feats.index("Close")
    window = 20          # small window so the smoke is quick
    epochs = 40

    print("=" * 60)
    print("stock-price-lstm offline smoke (synthetic data, torch LSTM)")
    print("=" * 60)

    # 1. deterministic offline price series -------------------------------
    df = synthetic_prices(n=300, seed=7)[feats]
    print("synthetic series: {} rows, close {:.2f} -> {:.2f}".format(
        len(df), df["Close"].iloc[0], df["Close"].iloc[-1]))

    # 2. split + scale + window ------------------------------------------
    train_df, val_df, test_df = chronological_split(df, train_frac=0.7, val_frac=0.15)
    scaler = fit_scaler(train_df.values)
    train_arr = scaler.transform(train_df.values)
    val_arr = scaler.transform(val_df.values)

    X_tr, y_tr = make_windows(train_arr, window, target_idx=target_idx)
    X_va, y_va = make_windows(val_arr, window, target_idx=target_idx)
    print("windows: train {}  val {}  (window={}, features={})".format(
        len(X_tr), len(X_va), window, len(feats)))

    # 3. train a tiny LSTM a few steps -----------------------------------
    model = build_model(window_size=window, n_features=len(feats),
                        hidden_units=16, num_layers=1, dropout=0.0)
    X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.float32).view(-1, 1)

    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    print("\ntraining (loss should trend down):")
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_tr_t)
        loss = loss_fn(pred, y_tr_t)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        print("  epoch {:>2}/{}  train_loss = {:.5f}".format(epoch, epochs, float(loss)))

    assert losses[-1] < losses[0], "training loss did not decrease"
    print("loss decreased: {:.5f} -> {:.5f}  OK".format(losses[0], losses[-1]))

    # 4. save/load round-trip + next-step forecast -----------------------
    os.makedirs("data/models", exist_ok=True)
    ckpt = os.path.join("data", "models", "SMOKE.pt")
    save_model(model, ckpt)
    model = load_model(ckpt)

    window_df = test_df[feats].iloc[:window]
    actual_next = float(test_df["Close"].iloc[window])
    yhat = predict_next(model, scaler, window_df, target_idx=target_idx)
    print("\nnext-step forecast:")
    print("  predicted next close = {:.2f}".format(yhat))
    print("  actual    next close = {:.2f}".format(actual_next))
    print("  abs error            = {:.2f}".format(abs(yhat - actual_next)))

    # 5. batch metrics vs naive baseline ---------------------------------
    test_arr = scaler.transform(test_df.values)
    X_te, y_te = make_windows(test_arr, window, target_idx=target_idx)
    yhat_scaled = model.predict(X_te).reshape(-1)

    dummy = np.zeros((len(yhat_scaled), test_df.shape[1]))
    dummy[:, target_idx] = yhat_scaled
    yhat_seq = scaler.inverse_transform(dummy)[:, target_idx]
    dummy[:, target_idx] = y_te
    y_true = scaler.inverse_transform(dummy)[:, target_idx]

    naive = naive_forecast(y_true)
    print("\ntest-set metrics (LSTM vs naive):")
    print("  LSTM   MSE {:.3f}  MAE {:.3f}  MAPE {:.2f}%".format(
        mse(y_true, yhat_seq), mae(y_true, yhat_seq), mape(y_true, yhat_seq)))
    print("  naive  MSE {:.3f}  MAE {:.3f}  MAPE {:.2f}%".format(
        mse(y_true, naive), mae(y_true, naive), mape(y_true, naive)))

    print("\nSMOKE OK")


if __name__ == "__main__":
    main()
