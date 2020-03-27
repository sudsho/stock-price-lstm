"""train an LSTM on a single ticker.

usage: python -m src.train --ticker AAPL --config configs/default.yaml
"""
import argparse
import os
import logging

import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.data import fetch_ticker
from src.preprocess import make_windows, chronological_split, fit_scaler
from src.model import build_model
from src.utils import load_config, setup_logging, ensure_dir


log = logging.getLogger("train")


def _set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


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
    ckpt_path = os.path.join(cfg["paths"]["model_dir"], "{0}.h5".format(ticker))

    cbs = [
        EarlyStopping(monitor="val_loss", patience=cfg["train"]["patience"],
                      restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
    ]

    log.info("training %s on %d windows", ticker, len(X_tr))
    model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=cfg["train"]["epochs"],
        batch_size=cfg["train"]["batch_size"],
        shuffle=cfg["train"]["shuffle"],
        callbacks=cbs,
        verbose=2,
    )

    joblib.dump(scaler, os.path.join(cfg["paths"]["model_dir"], "{0}_scaler.pkl".format(ticker)))
    log.info("saved model to %s", ckpt_path)

    # quick training-set fit summary so we have a number to look at
    yhat = model.predict(X_va).reshape(-1)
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
