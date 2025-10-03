# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utils import load_csv
from pathlib import Path

# Add pastel gradient background using custom CSS
st.markdown(
    """
    <style>
    body {
        background: linear-gradient(135deg, #e0e7ff 0%, #fce7f3 50%, #c4b5fd 100%) !important;
    }
    .stApp {
        background: linear-gradient(135deg, #e0e7ff 0%, #fce7f3 50%, #c4b5fd 100%) !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.set_page_config(layout="wide", page_title="Stock Forecast Dashboard")
st.title("📈 Stock Forecast Dashboard")

ticker = st.sidebar.text_input("Ticker", "AAPL").upper()
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2025-01-01"))

show_prophet = st.sidebar.checkbox("Show Prophet", True)
show_lstm = st.sidebar.checkbox("Show LSTM", True)
rolling_window = st.sidebar.number_input("Rolling RMSE window", min_value=5, max_value=200, value=30)

# load data
try:
    df = load_csv(f"data/{ticker}.csv")
except FileNotFoundError:
    st.error("CSV not found. Run data_fetch.py or place CSV in data/")
    st.stop()

df = df[(df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))]
df = df.reset_index(drop=True)

st.subheader(f"{ticker} Data ({len(df)} rows)")
st.dataframe(df.tail(10))

models_folder = Path('models')
predictions = pd.DataFrame({'Date': df['Date'], 'Actual': df['Close']})

if show_prophet:
    prophet_csv = models_folder / f"{ticker}_prophet_predictions.csv"
    if prophet_csv.exists():
        predictions = predictions.merge(
            pd.read_csv(prophet_csv, parse_dates=['Date'])[['Date', 'Prophet_Pred']],
            on='Date', how='left'
        )
    else:
        st.warning("Prophet predictions not found.")

if show_lstm:
    lstm_csv = models_folder / f"{ticker}_lstm_predictions.csv"
    if lstm_csv.exists():
        predictions = predictions.merge(
            pd.read_csv(lstm_csv, parse_dates=['Date'])[['Date', 'LSTM_Pred']],
            on='Date', how='left'
        )
    else:
        st.warning("LSTM predictions not found.")

# Ensure all relevant columns are numeric
for col in ['Actual', 'Prophet_Pred', 'LSTM_Pred']:
    if col in predictions.columns:
        predictions[col] = pd.to_numeric(predictions[col], errors='coerce')

predictions = predictions.set_index('Date')

fig = go.Figure()
fig.add_trace(go.Scatter(x=predictions.index, y=predictions['Actual'], mode='lines', name='Actual'))
for col, name in [('Prophet_Pred', 'Prophet'), ('LSTM_Pred', 'LSTM')]:
    if col in predictions.columns:
        fig.add_trace(go.Scatter(x=predictions.index, y=predictions[col], mode='lines', name=name))

fig.update_layout(title=f"{ticker} Actual vs Predictions", xaxis_title="Date", yaxis_title="Price", template='plotly_white')
st.plotly_chart(fig, use_container_width=True)

def rolling_rmse(true, pred, w):
    return pd.Series((true - pred) ** 2).rolling(w).mean().apply(np.sqrt)

st.subheader("Rolling RMSE")
fig2 = go.Figure()

if 'Prophet_Pred' in predictions.columns:
    fig2.add_trace(go.Scatter(
        x=predictions.index,
        y=rolling_rmse(predictions['Actual'], predictions['Prophet_Pred'], rolling_window),
        name='Prophet'
    ))
if 'LSTM_Pred' in predictions.columns:
    fig2.add_trace(go.Scatter(
        x=predictions.index,
        y=rolling_rmse(predictions['Actual'], predictions['LSTM_Pred'], rolling_window),
        name='LSTM'
    ))

fig2.update_layout(title=f"{rolling_window}-day Rolling RMSE", xaxis_title='Date', yaxis_title='RMSE', template='plotly_white')
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Metrics")
metrics = []
for col, name in [('ARIMA_Pred', 'ARIMA'), ('Prophet_Pred', 'Prophet'), ('LSTM_Pred', 'LSTM')]:
    if col in predictions.columns:
        valid = predictions[col].dropna()
        if not valid.empty:
            idx = valid.index
            rm = np.sqrt(((predictions.loc[idx, 'Actual'] - predictions.loc[idx, col]) ** 2).mean())
            metrics.append({'Model': name, 'RMSE': float(rm)})
st.table(pd.DataFrame(metrics))