import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="ML Stock Dashboard", layout="wide")
st.title("📈 ML-Based Stock Trend Prediction Dashboard")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Settings")

stock_map = {
    "TCS (India)": "TCS.NS",
    "Infosys (India)": "INFY.NS",
    "Reliance (India)": "RELIANCE.NS",
    "HDFC Bank (India)": "HDFCBANK.NS",
    "ICICI Bank (India)": "ICICIBANK.NS",
    "SBI (India)": "SBIN.NS",
    "Apple (US)": "AAPL",
    "Microsoft (US)": "MSFT",
    "Google (US)": "GOOGL",
    "Amazon (US)": "AMZN",
    "Tesla (US)": "TSLA",
    "NVIDIA (US)": "NVDA"
}

selected_stock = st.sidebar.selectbox("Select a Stock", list(stock_map.keys()))
ticker = st.sidebar.text_input("Or enter custom Yahoo ticker", stock_map[selected_stock])

# ---------------- LOAD DATA ----------------
data = yf.download(ticker, period="1y")

if data.empty:
    st.error("No data found. Please check the ticker.")
    st.stop()

# ---------------- PREP DATA ----------------
close = data["Close"].values.flatten()

# ---------------- RSI ----------------
delta = np.diff(close)
gain = np.where(delta > 0, delta, 0)
loss = np.where(delta < 0, -delta, 0)

window = 14
avg_gain = pd.Series(gain).rolling(window).mean()
avg_loss = pd.Series(loss).rolling(window).mean()

rs = avg_gain / avg_loss
rsi = 100 - (100 / (1 + rs))
rsi = np.insert(rsi.values, 0, np.nan)

# ---------------- MACD (MANUAL) ----------------
ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
ema26 = pd.Series(close).ewm(span=26, adjust=False).mean().values

macd = ema12 - ema26
signal_line = pd.Series(macd).ewm(span=9, adjust=False).mean().values
macd_hist = macd - signal_line

# MACD status
macd_trend = "Bullish 📈" if macd[-1] > signal_line[-1] else "Bearish 📉"

# ---------------- FEATURES ----------------
ma20 = pd.Series(close).rolling(20).mean().values
ma50 = pd.Series(close).rolling(50).mean().values

# ---------------- TARGET ----------------
future = close[1:]
current = close[:-1]

X = np.column_stack([ma20[:-1], ma50[:-1]])
y = (future > current).astype(int)

# Clean NaNs
mask = ~np.isnan(X).any(axis=1)
X = X[mask]
y = y[mask]

rsi_clean = rsi[1:][mask]
macd_clean = macd[1:][mask]
signal_clean = signal_line[1:][mask]

close_clean = close[1:][mask]
ma20_clean = ma20[1:][mask]
ma50_clean = ma50[1:][mask]

# ---------------- TRAIN / TEST ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, shuffle=False
)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# ---------------- PREDICTION ----------------
latest_features = X[-1].reshape(1, -1)
ml_pred = model.predict(latest_features)[0]
confidence = model.predict_proba(latest_features)[0][ml_pred]

latest_rsi = rsi_clean[-1]
latest_macd = macd_clean[-1]
latest_signal = signal_clean[-1]

# ---------------- FINAL DECISION LOGIC ----------------
if ml_pred == 1 and latest_rsi < 40 and latest_macd > latest_signal:
    signal = "🟢 STRONG BUY"
elif ml_pred == 1 and latest_macd > latest_signal:
    signal = "🟢 BUY"
elif ml_pred == 0 and latest_rsi > 60 and latest_macd < latest_signal:
    signal = "🔴 STRONG SELL"
else:
    signal = "🟡 HOLD"

# RSI Zone
if latest_rsi < 30:
    rsi_zone = "Oversold"
elif latest_rsi > 70:
    rsi_zone = "Overbought"
else:
    rsi_zone = "Neutral"

# ---------------- METRICS ----------------
st.subheader("📊 Key Metrics")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Model Accuracy", f"{accuracy*100:.2f}%")
c2.metric("Prediction Confidence", f"{confidence*100:.2f}%")
c3.metric("RSI (14)", f"{latest_rsi:.2f}", rsi_zone)
c4.metric("MACD Trend", macd_trend)
c5.metric("Final Signal", signal)

# ---------------- PRICE CHART ----------------
st.subheader("📉 Price Trend with Moving Averages")

chart_df = pd.DataFrame({
    "Close": close_clean,
    "MA 20": ma20_clean,
    "MA 50": ma50_clean
})

st.line_chart(chart_df)

# ---------------- MACD CHART ----------------
st.subheader("📊 MACD Indicator")

macd_df = pd.DataFrame({
    "MACD": macd_clean,
    "Signal Line": signal_clean
})

st.line_chart(macd_df)

# ---------------- EXPLANATION ----------------
with st.expander("🧠 Indicator & ML Response Explanation"):
    st.markdown("""
    **MACD** measures trend strength and momentum using exponential averages.  
    **RSI** detects overbought/oversold zones.  
    **Machine Learning** predicts directional bias.

    ✅ A trade signal is generated **only when indicators confirm the ML output**,  
    which reduces false signals.

    ⚠️ Educational project only.
    """)

st.success("✅ Dashboard updated with MACD successfully")