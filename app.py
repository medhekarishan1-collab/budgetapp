import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import timedelta
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression

# ---------------- Streamlit Config ----------------
st.set_page_config(page_title="AI Finance Dashboard", page_icon="📈", layout="wide")

# ---------------- CSS for polish ----------------
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 1rem;}
.metric-card {
    background: #111827;
    padding: 15px;
    border-radius: 18px;
    border: 1px solid #1f2937;
}
.small {opacity:0.75;}
</style>
""", unsafe_allow_html=True)

# ---------------- Stock Universe ----------------
# You can add more NSE / US tickers as you want
stock_map = {
    "TCS (NSE)": "TCS.NS",
    "Infosys (NSE)": "INFY.NS",
    "Reliance (NSE)": "RELIANCE.NS",
    "HDFC Bank (NSE)": "HDFCBANK.NS",
    "ICICI Bank (NSE)": "ICICIBANK.NS",
    "SBI (NSE)": "SBIN.NS",
    "Apple (US)": "AAPL",
    "Microsoft (US)": "MSFT",
    "NVIDIA (US)": "NVDA",
    "Google (US)": "GOOGL",
    "Tesla (US)": "TSLA",
}

# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Controls")
pick = st.sidebar.selectbox("Pick a Stock", list(stock_map.keys()))
ticker = stock_map[pick]

period = st.sidebar.selectbox("History", ["6mo", "1y", "2y", "5y"], index=1)
ma_short = st.sidebar.slider("MA Short", 5, 50, 20)
ma_long = st.sidebar.slider("MA Long", 20, 200, 50)

forecast_days = st.sidebar.slider("Forecast Days", 3, 30, 7)

# ---------------- Header ----------------
st.title("📈 AI Finance Dashboard")
st.caption("Interactive Trading + Risk + Forecasting demo using Streamlit + yfinance + Plotly")

# ---------------- Fetch Data ----------------
@st.cache_data(show_spinner=False)
def load_data(ticker, period):
    df = yf.download(ticker, period=period, auto_adjust=False)
    return df

df = load_data(ticker, period)

if df.empty:
    st.error("No data returned from yfinance. Try another stock.")
    st.stop()

# ✅ FIX MultiIndex columns (important for NSE)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.dropna()
df["Return"] = df["Close"].pct_change()
df["MA_S"] = df["Close"].rolling(ma_short).mean()
df["MA_L"] = df["Close"].rolling(ma_long).mean()


# ---------------- Info (Company Name etc.) ----------------
info = {}
try:
    info = yf.Ticker(ticker).info
except:
    info = {}

name = info.get("shortName", pick)
sector = info.get("sector", "—")
industry = info.get("industry", "—")

# ---------------- Top bar metrics ----------------
latest = float(df["Close"].iloc[-1])
prev = float(df["Close"].iloc[-2])
chg = (latest - prev) / prev * 100

ann_ret = float(df["Return"].mean() * 252)
ann_vol = float(df["Return"].std() * np.sqrt(252))
sharpe = (ann_ret / ann_vol) if ann_vol > 0 else 0
var95 = float(np.nanpercentile(df["Return"].dropna(), 5))  # 5% quantile

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Company", name)
c2.metric("Ticker", ticker)
c3.metric("Last Price", f"{latest:,.2f}", f"{chg:+.2f}%")
c4.metric("Sharpe (approx)", f"{sharpe:.2f}")
c5.metric("VaR 95% (1-day)", f"{var95*100:.2f}%")

st.markdown("---")

# ---------------- Charts Row ----------------
left, right = st.columns([2.2, 1])

# ---------- Candlestick + MA + Volume ----------
with left:
    st.subheader("🕯️ Candlestick + Volume + Moving Averages")

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Candlestick"
    ))

    fig.add_trace(go.Scatter(x=df.index, y=df["MA_S"], mode="lines", name=f"MA {ma_short}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["MA_L"], mode="lines", name=f"MA {ma_long}"))

    fig.update_layout(
        height=520,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=10, r=10, t=40, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Volume chart
    fig_vol = px.bar(df, x=df.index, y="Volume", title="Volume", template="plotly_dark", height=220)
    fig_vol.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_vol, use_container_width=True)

# ---------- Returns distribution + signal ----------
with right:
    st.subheader("📊 Returns + Signal")

    # Signal
    sig = "BUY ✅" if df["MA_S"].iloc[-1] > df["MA_L"].iloc[-1] else "SELL ❌"
    st.success(f"Signal: **{sig}**")
    st.caption("Rule: MA(short) > MA(long) ⇒ BUY else SELL")

    st.write("")
    fig_hist = px.histogram(
        df.dropna(),
        x="Return",
        nbins=40,
        title="Daily Returns Distribution",
        template="plotly_dark",
        height=280
    )
    fig_hist.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_hist, use_container_width=True)

    # Drawdown
    df["Cum"] = (1 + df["Return"].fillna(0)).cumprod()
    df["Peak"] = df["Cum"].cummax()
    df["Drawdown"] = (df["Cum"] - df["Peak"]) / df["Peak"]

    fig_dd = px.area(
        df,
        x=df.index,
        y="Drawdown",
        title="Drawdown (Risk Pain)",
        template="plotly_dark",
        height=240
    )
    fig_dd.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_dd, use_container_width=True)

st.markdown("---")

# ---------------- Forecast Section ----------------
st.subheader("🤖 Next Price Forecast (Simple ML Demo)")
st.caption("This uses a lightweight Linear Regression on recent trend. Not for real trading. Perfect for demo.")

df2 = df.reset_index().copy()
df2["t"] = np.arange(len(df2))

X = df2[["t"]].values
y = df2["Close"].values

model = LinearRegression()
model.fit(X, y)

future_t = np.arange(len(df2), len(df2) + forecast_days)
future_dates = [df2["Date"].iloc[-1] + timedelta(days=i+1) for i in range(forecast_days)]
forecast = model.predict(future_t.reshape(-1, 1))

pred_df = pd.DataFrame({"Date": future_dates, "Predicted Close": forecast})
hist_plot = df[["Close"]].reset_index().rename(columns={"index": "Date"})

f1, f2 = st.columns([2, 1])

with f1:
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=hist_plot["Date"], y=hist_plot["Close"],
        mode="lines", name="Historical Close"
    ))
    fig_pred.add_trace(go.Scatter(
        x=pred_df["Date"], y=pred_df["Predicted Close"],
        mode="lines+markers", name="Forecast"
    ))
    fig_pred.update_layout(height=420, template="plotly_dark", title="Historical + Forecast")
    st.plotly_chart(fig_pred, use_container_width=True)

with f2:
    st.markdown("### 📌 Forecast Table")
    st.dataframe(pred_df, use_container_width=True, height=380)

st.markdown("---")

# ---------------- Download & Raw Data ----------------
st.subheader("⬇️ Export")
csv = df.to_csv().encode("utf-8")
st.download_button("Download Stock Data CSV", data=csv, file_name=f"{ticker}_data.csv", mime="text/csv")

with st.expander("See Raw Data (last 20 rows)"):
    st.dataframe(df.tail(20), use_container_width=True)
