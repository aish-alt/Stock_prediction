import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os

os.makedirs("models", exist_ok=True)

print("Downloading data...")

data = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

close_data = data['Close'].values.reshape(-1, 1)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(close_data)

X, y = [], []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(close_data[i])

X = np.array(X)
y = np.array(y)

split = int(0.8 * len(X))

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("Training Random Forest...")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(
    X_train.reshape(X_train.shape[0], -1),
    y_train.ravel()
)

joblib.dump(rf, "models/rf_model.pkl")

print("Random Forest model saved.")

rf_pred = rf.predict(
    X_test.reshape(X_test.shape[0], -1)
)

r2 = r2_score(y_test, rf_pred)
mae = mean_absolute_error(y_test, rf_pred)
rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

print("\n===== MODEL EVALUATION =====")
print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")
print("===========================\n")

print("✅ Training Complete!")