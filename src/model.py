"""LSTM regressor.

Originally this project used tf.keras. TensorFlow 2.1.0 (see the old
requirements pin) does not install on Python 3.11, so the model is now a
small, equivalent PyTorch LSTM. The public helpers (build_model, save_model,
load_model, and the model's own .predict) keep the same shapes and behaviour
the rest of the code and tests expect.
"""
import numpy as np
import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """Stacked LSTM -> Dropout -> Dense(1), a single regression output."""

    def __init__(self, window_size, n_features, hidden_units=64, num_layers=2,
                 dropout=0.2):
        super().__init__()
        self.window_size = window_size
        self.n_features = n_features
        self.hidden_units = hidden_units
        self.num_layers = num_layers
        self.dropout_p = dropout

        # nn.LSTM only applies dropout between stacked layers, so a single
        # layer gets no inter-layer dropout (matches the Keras behaviour of
        # a dropout layer after the recurrent stack, which we add separately).
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_units,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_units, 1)

    def forward(self, x):
        out, _ = self.lstm(x)           # (B, T, H)
        last = out[:, -1, :]            # (B, H) -- last timestep
        return self.head(self.dropout(last))  # (B, 1)

    @torch.no_grad()
    def predict(self, x):
        """Convenience numpy-in / numpy-out inference, like the old Keras API."""
        self.eval()
        t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return self.forward(t).cpu().numpy()


def build_model(window_size, n_features, hidden_units=64, num_layers=2,
                dropout=0.2, learning_rate=0.001, loss="mse"):
    """Build a stacked LSTM. Returns the module (uncompiled, torch style).

    learning_rate / loss are accepted for backwards-compatible call sites; the
    optimizer and loss are created in the training loop (see src/train.py).
    """
    model = LSTMRegressor(
        window_size=window_size,
        n_features=n_features,
        hidden_units=hidden_units,
        num_layers=num_layers,
        dropout=dropout,
    )
    return model


def save_model(model, path):
    """Persist enough to rebuild the module and its weights."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "window_size": model.window_size,
                "n_features": model.n_features,
                "hidden_units": model.hidden_units,
                "num_layers": model.num_layers,
                "dropout": model.dropout_p,
            },
        },
        path,
    )


def load_model(path):
    """Rebuild a LSTMRegressor from a file written by save_model."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    model = LSTMRegressor(**cfg)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
