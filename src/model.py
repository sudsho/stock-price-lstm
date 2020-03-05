"""tf.keras LSTM regressor."""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


def build_model(window_size, n_features, hidden_units=64, num_layers=2, dropout=0.2):
    """Build a stacked LSTM. Output is a single regression value."""
    m = Sequential()
    for i in range(num_layers):
        return_sequences = (i < num_layers - 1)
        if i == 0:
            m.add(LSTM(hidden_units, return_sequences=return_sequences,
                       input_shape=(window_size, n_features)))
        else:
            m.add(LSTM(hidden_units, return_sequences=return_sequences))
        m.add(Dropout(dropout))
    m.add(Dense(1))
    return m
