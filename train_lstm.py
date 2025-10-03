# train_lstm.py
import numpy as np
import pandas as pd
from utils import load_csv, time_split, rmse, mae, mape, direction_accuracy, save_joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--ticker', default='AAPL')
parser.add_argument('--test_size', type=float, default=0.2)
parser.add_argument('--seq_len', type=int, default=60)
parser.add_argument('--epochs', type=int, default=30)
args = parser.parse_args()

ticker = args.ticker
SEQ_LEN = args.seq_len
EPOCHS = args.epochs

df = load_csv(f"data/{ticker}.csv")

# Ensure Close is numeric
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

# features
df['return'] = df['Close'].pct_change()
df['ma10'] = df['Close'].rolling(10).mean()
df['ma50'] = df['Close'].rolling(50).mean()
df['vol_20'] = df['return'].rolling(20).std()
df = df.dropna().reset_index(drop=True)

train, test = time_split(df, test_size=args.test_size)
features = ['Close','ma10','ma50','vol_20']

# scale using train only
scaler = MinMaxScaler()
scaler.fit(train[features])

scaled = scaler.transform(df[features])

X_all, y_all = [], []
for i in range(SEQ_LEN, len(scaled)):
    X_all.append(scaled[i-SEQ_LEN:i])
    y_all.append(scaled[i,0])
X_all = np.array(X_all)
y_all = np.array(y_all)

split_idx = len(train) - SEQ_LEN
X_train = X_all[:split_idx]
y_train = y_all[:split_idx]
X_test = X_all[split_idx:]
y_test = y_all[split_idx:]

print("Shapes:", X_train.shape, X_test.shape)

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(32),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
model.fit(X_train, y_train, validation_split=0.1, epochs=EPOCHS, batch_size=32, callbacks=[es])

pred_scaled = model.predict(X_test).reshape(-1)
dummy = np.zeros((len(pred_scaled), len(features)))
dummy[:,0] = pred_scaled
pred_inv = scaler.inverse_transform(dummy)[:,0]

dummy_true = np.zeros((len(y_test), len(features)))
dummy_true[:,0] = y_test
true_inv = scaler.inverse_transform(dummy_true)[:,0]

# align dates for targets
test_dates = df['Date'].iloc[len(df) - len(X_test):].values

models_dir = Path('models'); models_dir.mkdir(exist_ok=True)
model.save(models_dir / f"{ticker}_lstm_model.h5")
save_joblib(scaler, models_dir / f"{ticker}_scaler.pkl")

pred_df = pd.DataFrame({'Date': test_dates, 'Close': true_inv, 'LSTM_Pred': pred_inv})
pred_df.to_csv(models_dir / f"{ticker}_lstm_predictions.csv", index=False)

print("LSTM RMSE:", rmse(true_inv, pred_inv))
print("LSTM MAE:", mae(true_inv, pred_inv))
print("LSTM MAPE:", mape(true_inv, pred_inv))
print("LSTM Direction Acc:", direction_accuracy(true_inv, pred_inv))