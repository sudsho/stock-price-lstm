"""load a trained model and predict.

predict.predict_next(model, scaler, df, window_size) takes a recent slice of
the OHLCV dataframe and returns the predicted next-day Close (un-scaled).
"""
import os
import numpy as np
import joblib

from src.model import load_model as _load_model


def load_artifacts(ticker, model_dir):
    model_path = os.path.join(model_dir, "{0}.pt".format(ticker))
    scaler_path = os.path.join(model_dir, "{0}_scaler.pkl".format(ticker))
    model = _load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_next(model, scaler, df_window, target_idx=3):
    """df_window: pandas DataFrame with the last `window_size` rows of features."""
    if hasattr(df_window, "values"):
        arr_raw = df_window.values
    else:
        arr_raw = np.asarray(df_window)

    arr = scaler.transform(arr_raw)
    x = arr.reshape(1, arr.shape[0], arr.shape[1])
    yhat_scaled = float(model.predict(x)[0, 0])

    # invert just the target column. zero out the rest then untransform.
    dummy = np.zeros((1, arr_raw.shape[1]))
    dummy[0, target_idx] = yhat_scaled
    yhat = float(scaler.inverse_transform(dummy)[0, target_idx])
    return yhat
