📈 TRADE SENSE  
Stock Trend Prediction using XGBoost & LSTM

TRADE SENSE is an interactive Streamlit-based stock market analysis and prediction application that combines machine learning, deep learning, and news sentiment analysis to provide actionable insights into stock price trends.

🚀 Features

- 📊 Historical stock price visualization  
- 🧠 Stock price prediction using **XGBoost**  
- 🔮 Time-series forecasting using **LSTM**  
- 📰 Real-time financial news fetching  
- 💬 Sentiment analysis on stock-related news  
- 📈 Actual vs Predicted price comparison  
- ⚡ Fast, interactive dashboard with Streamlit  

🛠️ Tech Stack

- **Framework:** Streamlit  
- **Data Source:** Yahoo Finance (yfinance)  
- **Machine Learning:** XGBoost, Scikit-learn  
- **Deep Learning:** TensorFlow / Keras (LSTM)  
- **Data Processing:** Pandas, NumPy  
- **Visualization:** Matplotlib, Seaborn  
- **NLP:** TextBlob  
- **News API:** Alpha Vantage  

📂 Project Structure
├── tradesense.py
├── requirements.txt
├── README.md

## 📊 Workflow

1. User enters a stock symbol (e.g., AAPL, MSFT)
2. Application fetches 2 years of historical data
3. Technical indicators are generated (SMA, Returns)
4. Models trained:
   - XGBoost for next-day prediction
   - LSTM for sequence-based forecasting
5. Recent stock-related news is fetched
6. Sentiment analysis is performed on news articles
7. Predictions and insights are visualized

## 🧠 Models Used

### 🔹 XGBoost
- Uses engineered technical indicators
- Predicts next-day closing price

### 🔹 LSTM
- Uses 60-day sliding window
- Captures long-term time-series dependencies

## 📰 News Sentiment Analysis

- Fetches latest news using Alpha Vantage API
- Sentiment classification:
  - 🟢 Positive
  - 🟡 Neutral
  - 🔴 Negative

## ⚙️ Installation & Usage

### Clone the repository
bash
git clone https://github.com/kammabhargav8008/Tradesense.git
cd Tradesense

Bash
pip install -r requirements.txt

Bash
streamlit run tradesense.py

⚠️ Disclaimer

This application is built for educational purposes only.
Stock market predictions are inherently uncertain and risky.
Do not use this app for real financial trading.

🌟 Future Improvements

Add more indicators (RSI, MACD)

Multi-day forecasting

Model evaluation metrics (RMSE, MAE)

Portfolio-level insights

Deployment on Streamlit Cloud




