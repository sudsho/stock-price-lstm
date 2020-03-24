"""round-trip a tiny model through save/load and predict_next."""
import os
import tempfile

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from src.model import build_model
from src.predict import predict_next


def test_predict_next_returns_scalar():
    n_feats = 5
    w = 8
    arr = np.random.randn(50, n_feats).astype("float32")
    df = pd.DataFrame(arr, columns=["Open", "High", "Low", "Close", "Volume"])

    scaler = StandardScaler().fit(df.values)

    m = build_model(window_size=w, n_features=n_feats, hidden_units=4,
                    num_layers=1, dropout=0.0)

    yhat = predict_next(m, scaler, df.iloc[-w:], target_idx=3)
    assert isinstance(yhat, float)


def test_predict_next_save_load(tmp_path):
    n_feats = 5
    w = 6
    arr = np.random.randn(30, n_feats).astype("float32")
    df = pd.DataFrame(arr, columns=["Open", "High", "Low", "Close", "Volume"])

    scaler = StandardScaler().fit(df.values)
    m = build_model(window_size=w, n_features=n_feats, hidden_units=4,
                    num_layers=1, dropout=0.0)

    model_path = os.path.join(str(tmp_path), "m.h5")
    m.save(model_path)
    scaler_path = os.path.join(str(tmp_path), "s.pkl")
    joblib.dump(scaler, scaler_path)

    from tensorflow.keras.models import load_model
    m2 = load_model(model_path)
    s2 = joblib.load(scaler_path)

    y1 = predict_next(m, scaler, df.iloc[-w:])
    y2 = predict_next(m2, s2, df.iloc[-w:])
    assert abs(y1 - y2) < 1e-4
