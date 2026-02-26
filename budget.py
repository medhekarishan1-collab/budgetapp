import streamlit as st
import sqlite3
import pandas as pd
from datetime import date
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Budget Tracker", layout="wide")

# ---------------- DATABASE ----------------
conn = sqlite3.connect("finance.db", check_same_thread=False)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    date TEXT,
    category TEXT,
    amount REAL,
    note TEXT
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS net_worth (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    type TEXT,
    name TEXT,
    amount REAL
)
""")

conn.commit()

# ---------------- AUTH ----------------
def login():
    st.title("🔐 Login / Register")

    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            user = cur.execute(
                "SELECT * FROM users WHERE username=? AND password=?",
                (username, password)
            ).fetchone()

            if user:
                st.session_state.user_id = user[0]
                st.session_state.username = user[1]
                st.rerun()
            else:
                st.error("Invalid credentials")

    with tab2:
        new_user = st.text_input("New Username")
        new_pass = st.text_input("New Password", type="password")

        if st.button("Register"):
            try:
                cur.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (new_user, new_pass)
                )
                conn.commit()
                st.success("Registration successful! Login now.")
            except:
                st.error("Username already exists")

if "user_id" not in st.session_state:
    login()
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.success(f"👤 {st.session_state.username}")

page = st.sidebar.radio(
    "📂 Navigation",
    ["📊 Dashboard", "💸 Expenses", "🧠 Insights", "💼 Net Worth"]
)

if st.sidebar.button("Logout"):
    st.session_state.clear()
    st.rerun()

# ---------------- LOAD DATA ----------------
df = pd.read_sql("""
SELECT date, category, amount, note
FROM expenses
WHERE user_id = ?
ORDER BY date DESC
""", conn, params=(st.session_state.user_id,))

# ---------------- TITLE ----------------
st.title("💰 Personal Budget Tracker")
st.caption("Track • Analyse • Improve")

# ============================
# 📊 DASHBOARD
# ============================
if page == "📊 Dashboard":
    st.subheader("📊 Overview")

    if df.empty:
        st.info("Add expenses to see dashboard insights")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Spent (₹)", f"{df.amount.sum():,.0f}")
        col2.metric("Avg Spend (₹)", f"{df.amount.mean():,.0f}")
        col3.metric("Transactions", len(df))

        st.subheader("📈 Daily Spending Trend")
        daily = df.groupby("date")["amount"].sum()
        st.line_chart(daily)

# ============================
# 💸 EXPENSES
# ============================
if page == "💸 Expenses":
    st.subheader("➕ Add Daily Expense")

    with st.form("expense_form", clear_on_submit=True):
        exp_date = st.date_input("Date", date.today())
        category = st.selectbox(
            "Category",
            ["Food", "Travel", "Bills", "Rent", "Shopping", "Health", "Other"]
        )
        amount = st.number_input("Amount (₹)", min_value=0.0, step=10.0)
        note = st.text_input("Note (optional)")
        submit = st.form_submit_button("Add Expense")

    if submit and amount > 0:
        cur.execute("""
        INSERT INTO expenses (user_id, date, category, amount, note)
        VALUES (?, ?, ?, ?, ?)
        """, (
            st.session_state.user_id,
            exp_date.isoformat(),
            category,
            amount,
            note
        ))
        conn.commit()
        st.success("Expense auto-saved ✅")
        st.rerun()

    st.subheader("📚 Expense Library")
    st.dataframe(df, use_container_width=True)

# ============================
# 🧠 INSIGHTS
# ============================
if page == "🧠 Insights":
    st.subheader("🧠 Smart Spending Insights")

    if df.empty:
        st.info("Add some expenses to unlock insights")
    else:
        df["date"] = pd.to_datetime(df["date"])
        df["weekday"] = df["date"].dt.weekday

        if df[df.weekday >= 5]["amount"].mean() > df[df.weekday < 5]["amount"].mean():
            st.warning("🍕 You spend more on weekends than weekdays")

        top_category = df.groupby("category")["amount"].sum().idxmax()
        st.info(f"📌 Highest spending category: {top_category}")

# ============================
# 💼 NET WORTH
# ============================
if page == "💼 Net Worth":
    st.subheader("💼 Net Worth Tracker")

    with st.form("nw_form", clear_on_submit=True):
        nw_type = st.selectbox("Type", ["Asset", "Liability"])
        name = st.text_input("Name")
        amount = st.number_input("Amount (₹)", min_value=0.0, step=100.0)
        add = st.form_submit_button("Add")

    if add and amount > 0:
        cur.execute("""
        INSERT INTO net_worth (user_id, type, name, amount)
        VALUES (?, ?, ?, ?)
        """, (
            st.session_state.user_id,
            nw_type,
            name,
            amount
        ))
        conn.commit()
        st.success("Saved ✅")
        st.rerun()

    nw = pd.read_sql("""
    SELECT type, name, amount
    FROM net_worth
    WHERE user_id = ?
    """, conn, params=(st.session_state.user_id,))

    assets = nw[nw.type == "Asset"]["amount"].sum()
    liabilities = nw[nw.type == "Liability"]["amount"].sum()
    net = assets - liabilities

    col1, col2, col3 = st.columns(3)
    col1.metric("Assets (₹)", f"{assets:,.0f}")
    col2.metric("Liabilities (₹)", f"{liabilities:,.0f}")
    col3.metric("Net Worth (₹)", f"{net:,.0f}")

    st.subheader("📋 Breakdown")
    st.dataframe(nw, use_container_width=True)