import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="CDSL Analysis Dashboard", layout="wide")
st.title("📊 CDSL Fundamental & Technical Analysis Dashboard")

ticker = "CDSL.NS"

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data(ticker):
    return yf.download(ticker, period="2y")

@st.cache_data
def load_info(ticker):
    return yf.Ticker(ticker).info

data = load_data(ticker)
info = load_info(ticker)

if data.empty:
    st.error("Data not available")
    st.stop()

close = data["Close"].values.flatten()

# ---------------- FUNDAMENTAL SECTION ----------------
st.subheader("🏢 Fundamental Analysis")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Market Cap", f"₹ {info.get('marketCap', 0)/1e7:.0f} Cr")
c2.metric("P/E Ratio", f"{info.get('trailingPE', 'NA')}")
c3.metric("P/B Ratio", f"{info.get('priceToBook', 'NA')}")
c4.metric("ROE", f"{info.get('returnOnEquity', 0)*100:.2f}%")
c5.metric("Dividend Yield", f"{info.get('dividendYield', 0)*100:.2f}%")

st.caption(f"Sector: {info.get('sector','NA')} | Industry: {info.get('industry','NA')}")

st.markdown("---")

# ---------------- TECHNICAL INDICATORS ----------------
# Moving Averages
ma20 = pd.Series(close).rolling(20).mean().values
ma50 = pd.Series(close).rolling(50).mean().values

# RSI
delta = np.diff(close)
gain = np.where(delta > 0, delta, 0)
loss = np.where(delta < 0, -delta, 0)

avg_gain = pd.Series(gain).rolling(14).mean()
avg_loss = pd.Series(loss).rolling(14).mean()

rs = avg_gain / avg_loss
rsi = 100 - (100 / (1 + rs))
rsi = np.insert(rsi.values, 0, np.nan)

# MACD
ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
ema26 = pd.Series(close).ewm(span=26, adjust=False).mean().values

macd = ema12 - ema26
signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values

# ---------------- TECHNICAL SIGNAL ----------------
latest_close = close[-1]
latest_rsi = rsi[-1]
latest_macd = macd[-1]
latest_signal = signal[-1]

if latest_macd > latest_signal and latest_rsi < 70:
    tech_signal = "📈 Bullish"
elif latest_macd < latest_signal and latest_rsi > 30:
    tech_signal = "📉 Bearish"
else:
    tech_signal = "⚖️ Neutral"

# ---------------- TECHNICAL METRICS ----------------
st.subheader("📈 Technical Indicators")

t1, t2, t3 = st.columns(3)
t1.metric("Last Price", f"₹ {latest_close:.2f}")
t2.metric("RSI (14)", f"{latest_rsi:.2f}")
t3.metric("Technical Bias", tech_signal)

st.markdown("---")

# ---------------- PRICE CHART ----------------
st.subheader("📉 Price Trend with Moving Averages")

price_df = pd.DataFrame({
    "Close": close,
    "MA 20": ma20,
    "MA 50": ma50
}).dropna()

st.line_chart(price_df)

# ---------------- MACD CHART ----------------
st.subheader("📊 MACD Indicator")

macd_df = pd.DataFrame({
    "MACD": macd,
    "Signal Line": signal
}).dropna()

st.line_chart(macd_df)

# ---------------- RSI CHART ----------------
st.subheader("📊 RSI Indicator")

rsi_df = pd.DataFrame({"RSI": rsi}).dropna()
st.line_chart(rsi_df)

st.markdown("---")

# ---------------- INTERPRETATION ----------------
with st.expander("🧠 How to Interpret This Dashboard"):
    st.markdown("""
**Fundamentals**
- Strong market position as India’s leading depository
- Asset-light business with high ROE
- Earnings linked to capital market activity

**Technical Indicators**
- RSI shows momentum (overbought / oversold)
- MACD shows trend strength
- Moving averages show price direction

📌 This dashboard combines **business strength + market behavior**.
""")

st.success("✅ CDSL analysis loaded successfully")