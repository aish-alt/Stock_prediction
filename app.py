import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="AI Stock Dashboard", layout="wide")

st.title(" AI Stock Prediction Dashboard")

# Sidebar
st.sidebar.header("Settings")

stock = st.sidebar.selectbox(
    "Select Stock",
    ["AAPL", "TSLA", "GOOG", "MSFT", "AMZN"]
)

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Random Forest", "LSTM"]
)

# Load data
data = yf.download(stock, start="2020-01-01")

# Fix column issue (IMPORTANT)
if isinstance(data.columns, tuple):
    data.columns = [col[0] for col in data.columns]

# Layout
col1, col2 = st.columns(2)

# Chart
with col1:
    st.subheader("📈 Stock Price Chart")
    fig, ax = plt.subplots()
    ax.plot(data["Close"])
    ax.set_title(stock)
    st.pyplot(fig)

# Data
with col2:
    st.subheader("📊 Recent Data")
    st.write(data.tail())

# Load model
rf = joblib.load("models/rf_model.pkl")

# Prediction
st.subheader("🔮 Prediction")

if st.button("Predict Next Price"):

    close_data = data['Close'].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(close_data)

    X = []
    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i-60:i])

    X = np.array(X)

    last_input = X[-1].reshape(1, -1)

    if model_choice == "Random Forest":
        prediction = rf.predict(last_input)[0]
    else:
        # For now using RF as fallback
        prediction = rf.predict(last_input)[0]

    st.success(f"Predicted Price: ${prediction:.2f}")

    current_price = close_data[-1][0]

    if prediction > current_price:
        st.success("🟢 BUY Signal")
    else:
        st.error("🔴 SELL Signal")

# Insights
st.subheader("📌 Insights")

# FINAL FIX (no more error)
current_price = data['Close'].iloc[-1]
if hasattr(current_price, "item"):
    current_price = current_price.item()

st.write(f"Current Price: ${current_price:.2f}")
st.write(f"Selected Model: {model_choice}")