import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib
import os

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

print("Downloading data...")

data = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

close_data = data['Close'].values.reshape(-1,1)

# Scale data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(close_data)

# Create sequences
X, y = [], []
for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(close_data[i])

X, y = np.array(X), np.array(y)

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("Training LSTM model...")

# LSTM Model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=5, batch_size=32)

model.save("models/lstm_model.h5")

print("Training Random Forest...")

# Random Forest
rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train.reshape(X_train.shape[0], -1), y_train)

joblib.dump(rf, "models/rf_model.pkl")

print("✅ Training Complete! Models saved in 'models/' folder")