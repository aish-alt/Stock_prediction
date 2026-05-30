import ta

def add_indicators(df):
    df['SMA'] = ta.trend.sma_indicator(df['Close'], window=14)
    df['EMA'] = ta.trend.ema_indicator(df['Close'], window=14)
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)

    df['MACD'] = ta.trend.macd(df['Close'])

    bb = ta.volatility.BollingerBands(df['Close'])
    df['BB_high'] = bb.bollinger_hband()
    df['BB_low'] = bb.bollinger_lband()

    return df