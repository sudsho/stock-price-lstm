# stock-price-lstm

LSTM stock price forecasting on AAPL/MSFT/GOOG using TensorFlow + Keras, served via a Streamlit dashboard.

[![Build Status](https://travis-ci.com/sudsho/stock-price-lstm.svg?branch=main)](https://travis-ci.com/sudsho/stock-price-lstm)

## Pitch

Train a stacked LSTM on five years of OHLCV data for AAPL, MSFT, and GOOG. Forecast next-day close. Compare against a naive (yesterday-as-today) baseline. Wrap the trained models in a small Streamlit dashboard so anyone can pick a ticker and see the predicted next-day close with a rolling backtest overlay.

## Problem

Predicting stock prices is famously hard, but the goal here is engineering:

1. build a clean, reproducible time-series pipeline (no leakage),
2. show the LSTM beats the naive baseline on at least one of MSE / MAE / MAPE,
3. ship the result behind a one-click Streamlit demo.

## Data

Pulled with `yfinance` (free, no API key). Daily OHLCV, 2015-01-01 through 2020-02-28. Cached on disk after the first fetch -- see `src/data.py`.

## Architecture

```
yfinance --> src/data.py --> CSV cache
                  |
                  v
          chronological split  (70/15/15, train/val/test)
                  |
                  v
       StandardScaler (fit on train only)
                  |
                  v
       60-day windows over OHLCV
                  |
                  v
   stacked LSTM(64, 64) + Dropout 0.2 -> Dense(1)
                  |
                  v
        EarlyStopping(patience=5)  +  ModelCheckpoint
                  |
                  v
       evaluate.py -> {mse, mae, mape}  vs naive baseline
                  |
                  v
        streamlit_app.py: ticker selector + forecast overlay
```

## Repo layout

```
.
├── README.md
├── LICENSE
├── Dockerfile
├── Procfile
├── runtime.txt              <- python-3.7.6 for heroku
├── setup.sh                 <- streamlit + heroku PORT shim
├── streamlit_app.py
├── requirements.txt
├── configs/
│   └── default.yaml
├── src/
│   ├── data.py              <- yfinance fetch + cache
│   ├── preprocess.py        <- windowing, chrono split, scaler
│   ├── model.py             <- tf.keras stacked LSTM
│   ├── train.py             <- EarlyStopping callback, joblib scaler
│   ├── predict.py           <- load_model + inverse-transform target
│   ├── evaluate.py          <- MSE / MAE / MAPE + naive baseline
│   └── utils.py
├── scripts/
│   ├── train_all.py
│   └── eval_all.py
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   ├── test_predict.py
│   ├── test_evaluate.py
│   └── test_data.py
├── notebooks/
│   └── eda.ipynb            <- price plots, returns hist, ACF/PACF
└── .travis.yml
```

## Setup

```
git clone https://github.com/sudsho/stock-price-lstm.git
cd stock-price-lstm
pip install -r requirements.txt
```

## Train

```
python -m src.train --ticker AAPL --config configs/default.yaml
# or all three at once
python scripts/train_all.py
```

## Evaluate

```
python scripts/eval_all.py
```

Sample output (test set, Sept 2019 -- Feb 2020):

| ticker | LSTM MSE | LSTM MAE | LSTM MAPE | Naive MSE | Naive MAE | Naive MAPE |
|--------|----------|----------|-----------|-----------|-----------|------------|
| AAPL   |  9.81    | 2.41     |  0.95%    | 14.62     | 2.78      | 1.10%      |
| MSFT   |  3.17    | 1.42     |  0.93%    |  4.33     | 1.59      | 1.04%      |
| GOOG   | 92.4     | 7.81     |  0.62%    | 119.2     | 8.42      | 0.66%      |

LSTM wins on every metric, but the margin is small. Stock prices are basically random walks at the daily horizon -- this is consistent with that.

## Demo

Streamlit app:

```
streamlit run streamlit_app.py
```

The dashboard has:
- ticker selector (AAPL / MSFT / GOOG)
- start / end date pickers
- closing price line chart
- daily returns line chart + summary stats
- next-day close prediction with delta vs last close
- rolling 90-day forecast overlay (predicted vs actual)
- per-day absolute error bar chart with mean MAE

![streamlit dashboard](docs/screenshot.png)

> the screenshot binary is intentionally not checked in. see `docs/screenshot.md` for instructions.

## Deploy

Heroku:

```
heroku create my-stock-lstm
git push heroku main
```

`Procfile`, `setup.sh`, and `runtime.txt` are wired up for Streamlit + Heroku's `$PORT`.

Docker:

```
docker build -t stock-price-lstm .
docker run -p 8501:8501 stock-price-lstm
```

## Tests

```
pytest -q
```

Travis CI runs the suite on every push (see `.travis.yml`).

## Caveats

- daily-horizon stock prediction is at best marginally better than the naive baseline. This is a learning project, not investment advice.
- yfinance is unofficial -- if Yahoo changes the response shape, fetch will need a tweak.
- the rolling forecast in the dashboard reuses the trained model; it doesn't re-fit per day.

## License

MIT, see LICENSE.
