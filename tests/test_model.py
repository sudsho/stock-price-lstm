import numpy as np
import torch.nn as nn

from src.model import build_model, LSTMRegressor


def test_model_output_shape():
    m = build_model(window_size=20, n_features=5, hidden_units=8, num_layers=1, dropout=0.0)
    x = np.random.randn(3, 20, 5).astype("float32")
    y = m.predict(x)
    assert y.shape == (3, 1)


def test_model_two_layers():
    m = build_model(window_size=10, n_features=4, hidden_units=8, num_layers=2, dropout=0.1)
    # a 2-layer stacked LSTM, plus a dropout and a dense(1) head
    assert isinstance(m, LSTMRegressor)
    assert m.lstm.num_layers == 2
    assert isinstance(m.head, nn.Linear)
    assert m.head.out_features == 1
