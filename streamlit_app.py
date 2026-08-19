"""streamlit dashboard for the LSTM forecaster.

run with:
    streamlit run streamlit_app.py
"""
import os
import datetime as dt

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import fetch_ticker
from src.predict import load_artifacts, predict_next
from src.utils import load_config


st.set_page_config(page_title="stock-price-lstm", layout="wide")
st.title("stock-price-lstm")
st.write("LSTM next-day close forecast for AAPL / MSFT / GOOG")


@st.cache(allow_output_mutation=True, suppress_st_warning=True)
def get_data(ticker, start, end):
    return fetch_ticker(ticker, start, end)


cfg = load_config()

ticker = st.selectbox("ticker", cfg["data"]["tickers"], index=0)
start = st.date_input("start", value=dt.date(2017, 1, 1))
end = st.date_input("end", value=dt.date(2020, 2, 28))

if start >= end:
    st.error("start date must be before end date")
    st.stop()

df = get_data(ticker, str(start), str(end))
st.subheader("price")
st.line_chart(df["Close"])

st.subheader("returns")
returns = df["Close"].pct_change().dropna()
st.line_chart(returns)
st.write("mean daily return: {:.4f}".format(returns.mean()))
st.write("std daily return:  {:.4f}".format(returns.std()))


# next-day forecast section
st.subheader("next-day forecast")
model_dir = cfg["paths"]["model_dir"]
model_path = os.path.join(model_dir, "{0}.pt".format(ticker))

if not os.path.isfile(model_path):
    st.info("no trained model for {0} yet -- run `python -m src.train --ticker {0}`".format(ticker))
else:
    model, scaler = load_artifacts(ticker, model_dir)
    feats = cfg["preprocess"]["feature_cols"]
    w = cfg["preprocess"]["window_size"]
    target_idx = feats.index(cfg["preprocess"]["target_col"])

    window = df[feats].iloc[-w:]
    yhat = predict_next(model, scaler, window, target_idx=target_idx)
    last_close = float(df["Close"].iloc[-1])
    st.metric("predicted next close", "{:.2f}".format(yhat),
              delta="{:.2f}".format(yhat - last_close))

    # rolling backtest overlay -- predict each test point one step ahead
    st.subheader("rolling forecast overlay (last 90 days)")
    horizon = 90
    if len(df) > w + horizon:
        recent = df[feats].iloc[-(w + horizon):]
        from src.preprocess import make_windows
        arr = scaler.transform(recent.values)
        X, _ = make_windows(arr, w, target_idx=target_idx)
        yhat_scaled = model.predict(X).reshape(-1)

        dummy = np.zeros((len(yhat_scaled), recent.shape[1]))
        dummy[:, target_idx] = yhat_scaled
        yhat_seq = scaler.inverse_transform(dummy)[:, target_idx]

        idx = recent.index[w:]
        plot_df = pd.DataFrame({
            "actual": df["Close"].loc[idx].values,
            "predicted": yhat_seq,
        }, index=idx)
        st.line_chart(plot_df)

        # MAE chart -- abs error per day
        st.subheader("daily abs error")
        err = (plot_df["actual"] - plot_df["predicted"]).abs()
        st.bar_chart(err)
        st.write("test MAE: {:.3f}".format(err.mean()))
