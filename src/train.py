"""train an LSTM on a single ticker.

usage: python -m src.train --ticker AAPL --config configs/default.yaml

Ported from tf.keras to PyTorch (TensorFlow 2.1.0 does not install on
Python 3.11). The pipeline -- chronological split, scale on train only,
windowing, early stopping on val loss, joblib scaler -- is unchanged.
"""
import argparse
import os
import logging

import numpy as np
import joblib
import torch
import torch.nn as nn

from src.data import fetch_ticker
from src.preprocess import make_windows, chronological_split, fit_scaler
from src.model import build_model, save_model
from src.utils import load_config, setup_logging, ensure_dir


log = logging.getLogger("train")


def _set_seeds(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(ticker, config, seed=42):
    setup_logging()
    _set_seeds(seed)
    cfg = config

    log.info("fetching %s", ticker)
    df = fetch_ticker(ticker, cfg["data"]["start"], cfg["data"]["end"],
                      cache_dir=cfg["data"]["cache_dir"])

    feats = cfg["preprocess"]["feature_cols"]
    df = df[feats]

    train_df, val_df, test_df = chronological_split(
        df,
        train_frac=cfg["preprocess"]["train_frac"],
        val_frac=cfg["preprocess"]["val_frac"],
    )

    scaler = fit_scaler(train_df.values)
    train_arr = scaler.transform(train_df.values)
    val_arr = scaler.transform(val_df.values)

    w = cfg["preprocess"]["window_size"]
    target_idx = feats.index(cfg["preprocess"]["target_col"])

    X_tr, y_tr = make_windows(train_arr, w, target_idx=target_idx)
    X_va, y_va = make_windows(val_arr, w, target_idx=target_idx)

    model = build_model(
        window_size=w,
        n_features=len(feats),
        hidden_units=cfg["model"]["hidden_units"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
        learning_rate=cfg["model"]["learning_rate"],
        loss=cfg["model"]["loss"],
    )

    ensure_dir(cfg["paths"]["model_dir"])
    ckpt_path = os.path.join(cfg["paths"]["model_dir"], "{0}.pt".format(ticker))

    X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.float32).view(-1, 1)
    X_va_t = torch.as_tensor(X_va, dtype=torch.float32)
    y_va_t = torch.as_tensor(y_va, dtype=torch.float32).view(-1, 1)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["model"]["learning_rate"])
    loss_fn = nn.MSELoss()

    epochs = cfg["train"]["epochs"]
    batch_size = cfg["train"]["batch_size"]
    patience = cfg["train"]["patience"]
    shuffle = cfg["train"]["shuffle"]

    log.info("training %s on %d windows", ticker, len(X_tr))

    best_val = float("inf")
    best_state = None
    since_best = 0
    n = X_tr_t.shape[0]

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n) if shuffle else torch.arange(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        train_loss = total / max(n, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va_t), y_va_t)) if len(X_va_t) else float("nan")

        log.info("epoch %d/%d - train_loss %.4f - val_loss %.4f",
                 epoch, epochs, train_loss, val_loss)

        # early stopping + best-weights restore (the old EarlyStopping callback)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                log.info("early stopping at epoch %d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    save_model(model, ckpt_path)
    joblib.dump(scaler, os.path.join(cfg["paths"]["model_dir"], "{0}_scaler.pkl".format(ticker)))
    log.info("saved model to %s", ckpt_path)

    # quick val-set fit summary so we have a number to look at
    yhat = model.predict(X_va_t.numpy()).reshape(-1)
    val_mae = float(np.mean(np.abs(y_va - yhat)))
    log.info("val mae (scaled space) = %.4f", val_mae)
    return model, scaler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    run(args.ticker, cfg)


if __name__ == "__main__":
    main()
