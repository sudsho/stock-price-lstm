# stock-price-lstm

LSTM stock price forecasting on AAPL/MSFT/GOOG with TensorFlow + Keras, served via a Streamlit dashboard.

## Problem

Given the past N days of OHLCV data for a ticker, can we predict the next day's closing price better than a naive (yesterday = today) baseline? This repo trains a stacked LSTM in `tf.keras`, evaluates on a held-out chronological test set, and exposes a Streamlit dashboard for interactive forecasts.

## Setup

```
pip install -r requirements.txt
```

## Approach

1. fetch daily OHLCV with `yfinance` (cached on disk)
2. scale with `StandardScaler` fit on the training slice only
3. window into 60-day sequences
4. stacked LSTM, 2 layers, dropout 0.2
5. EarlyStopping on validation loss

## Demo

(coming -- screenshot will be added once the streamlit app stabilizes)

## License

MIT
