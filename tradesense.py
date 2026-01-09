
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from textblob import TextBlob
import requests

# Set page config
st.set_page_config(page_title="📈 TRADE SENSE", layout="wide")
st.title("📊 Stock Trend Prediction using XGBoost & LSTM")

# Input section
symbol = st.text_input("Enter Stock Symbol (e.g., AAPL, MSFT, GOOGL):", "AAPL")

# Function to fetch stock data
@st.cache_data(show_spinner=False)
def fetch_stock_data(symbol):
    end = datetime.now()
    start = end - timedelta(days=365 * 2)
    df = yf.download(symbol, start=start, end=end)
    df = df[['Close']]
    df.dropna(inplace=True)
    return df

# Fetch stock data
data = fetch_stock_data(symbol)
st.subheader(f"📉 Historical Close Prices for {symbol}")
st.line_chart(data['Close'])

# Feature creation
data['Return'] = data['Close'].pct_change()
data['SMA_20'] = data['Close'].rolling(window=20).mean()
data['SMA_50'] = data['Close'].rolling(window=50).mean()
data.dropna(inplace=True)

# Preprocessing
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data[['Close']])

# Function to create LSTM dataset
def create_lstm_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

# Prepare LSTM data
X_lstm, y_lstm = create_lstm_dataset(data_scaled)
X_lstm = X_lstm.reshape(X_lstm.shape[0], X_lstm.shape[1], 1)
X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = train_test_split(X_lstm, y_lstm, test_size=0.2, shuffle=False)

# LSTM Model
lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True, input_shape=(X_train_lstm.shape[1], 1)))
lstm_model.add(Dropout(0.2))
lstm_model.add(LSTM(50, return_sequences=False))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer='adam', loss='mean_squared_error')
lstm_model.fit(X_train_lstm, y_train_lstm, epochs=5, batch_size=32, verbose=0)

lstm_pred_scaled = lstm_model.predict(X_test_lstm)
lstm_pred = scaler.inverse_transform(lstm_pred_scaled.reshape(-1, 1))

# XGBoost Model
data['Target'] = data['Close'].shift(-1)
data.dropna(inplace=True)
features = ['Close', 'SMA_20', 'SMA_50', 'Return']
X = data[features]
y = data['Target']
X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(X, y, test_size=0.2, shuffle=False)

xgb_model = XGBRegressor(objective='reg:squarederror', n_estimators=100)
xgb_model.fit(X_train_xgb, y_train_xgb)

xgb_pred = xgb_model.predict(X_test_xgb)

# News fetching function
def fetch_news(symbol):
    try:
        url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={symbol}&apikey=6J23PBP9PBZ0JCT6"
        response = requests.get(url)
        data = response.json()
        news_items = data['feed'][:5]  # Limit to 5 articles
        return news_items
    except Exception as e:
        return []

# Display news function
def display_news(news_items):
    st.subheader("📰 Recent News")
    for item in news_items:
        title = item.get("title", "")
        summary = item.get("summary", "")
        link = item.get("url", "")
        published = item.get("time_published", "")
        sentiment = TextBlob(summary).sentiment.polarity

        sentiment_str = "🟢 Positive" if sentiment > 0 else "🔴 Negative" if sentiment < 0 else "🟡 Neutral"
        with st.container():
            st.markdown(f"**{title}**")
            st.markdown(f"_Published: {published}_")
            st.markdown(f"[Read more]({link})")
            st.markdown(f"**Sentiment:** {sentiment_str}")
            st.markdown("---")

# Fetch news
news_items = fetch_news(symbol)
if news_items:
    display_news(news_items)
else:
    st.info("No news found or API limit reached.")

# Display model predictions
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🔮 XGBoost Prediction")
    fig1, ax1 = plt.subplots()
    ax1.plot(y_test_xgb.values, label='Actual')
    ax1.plot(xgb_pred, label='Predicted')
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.markdown("### 🔮 LSTM Prediction")
    fig2, ax2 = plt.subplots()
    ax2.plot(scaler.inverse_transform(y_test_lstm.reshape(-1, 1)), label='Actual')
    ax2.plot(lstm_pred, label='Predicted')
    ax2.legend()
    st.pyplot(fig2)

st.success("✅ Predictions Completed")
