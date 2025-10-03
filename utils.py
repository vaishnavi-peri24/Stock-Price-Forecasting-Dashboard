# utils.py
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from pathlib import Path

def load_csv(path_or_ticker):
    p = Path(path_or_ticker)
    if p.exists():
        df = pd.read_csv(p, parse_dates=['Date'])
    else:
        p2 = Path('data') / f"{path_or_ticker}.csv"
        if p2.exists():
            df = pd.read_csv(p2, parse_dates=['Date'])
        else:
            raise FileNotFoundError(f"CSV not found at {p} or {p2}")
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def time_split(df, test_size=0.2):
    n = len(df)
    split = int(n * (1 - test_size))
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()
    return train, test

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100

def direction_accuracy(y_true, y_pred):
    tr = np.diff(y_true)
    pr = np.diff(y_pred)
    return np.mean((tr > 0) == (pr > 0))

def save_joblib(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
