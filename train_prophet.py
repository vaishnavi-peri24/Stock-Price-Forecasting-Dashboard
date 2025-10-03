# train_prophet.py
from utils import load_csv, time_split, rmse, mae, mape, direction_accuracy, save_joblib
from prophet import Prophet
import pandas as pd
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--ticker', default='AAPL')
parser.add_argument('--test_size', type=float, default=0.2)
args = parser.parse_args()

ticker = args.ticker
df = load_csv(f"data/{ticker}.csv")
train, test = time_split(df, test_size=args.test_size)

# Prepare data for Prophet
prophet_df = train[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
prophet_df['ds'] = pd.to_datetime(prophet_df['ds'], errors='coerce')
prophet_df = prophet_df.dropna(subset=['ds'])

m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
m.fit(prophet_df)

# Ensure Date columns are datetime and drop NaT
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
test['Date'] = pd.to_datetime(test['Date'], errors='coerce')
test = test.dropna(subset=['Date'])

# Ensure Close is numeric for metrics
test['Close'] = pd.to_numeric(test['Close'], errors='coerce')

future = pd.DataFrame({'ds': df['Date']}).dropna(subset=['ds'])
forecast = m.predict(future)
forecast = forecast.set_index('ds')

# Align predictions with available test dates
common_dates = test['Date'][test['Date'].isin(forecast.index)]
prophet_pred = forecast.loc[common_dates, 'yhat'].values

models_dir = Path('models')
models_dir.mkdir(exist_ok=True)
save_joblib(m, models_dir / f"{ticker}_prophet.pkl")
pred_df = pd.DataFrame({
    'Date': common_dates.values,
    'Close': test.loc[common_dates.index, 'Close'].values,
    'Prophet_Pred': prophet_pred
})
pred_df.to_csv(models_dir / f"{ticker}_prophet_predictions.csv", index=False)

print("Prophet RMSE:", rmse(test.loc[common_dates.index, 'Close'].values, prophet_pred))
print("Prophet MAE:", mae(test.loc[common_dates.index, 'Close'].values, prophet_pred))
print("Prophet MAPE:", mape(test.loc[common_dates.index, 'Close'].values, prophet_pred))
print("Prophet Direction Acc:", direction_accuracy(test.loc[common_dates.index, 'Close'].values, prophet_pred))