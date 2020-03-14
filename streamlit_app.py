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
from src.utils import load_config


st.set_page_config(page_title="stock-price-lstm", layout="wide")
st.title("stock-price-lstm")
st.write("LSTM next-day close forecast for AAPL / MSFT / GOOG")


@st.cache(allow_output_mutation=True)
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
