
import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="MuleGuard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ MuleGuard")
st.subheader("Real-Time Mule Account Detection System")

# Load transaction data
df = pd.read_csv("data/transactions.csv")

# Summary metrics
total = len(df)
suspicious = int(df["is_suspicious"].sum())
normal = total - suspicious

col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", total)
col2.metric("Suspicious Transactions", suspicious)
col3.metric("Normal Transactions", normal)

st.divider()

# Transaction chart
st.subheader("Transaction Overview")

chart = pd.DataFrame({
    "Category": ["Normal", "Suspicious"],
    "Count": [normal, suspicious]
})

fig = px.pie(
    chart,
    names="Category",
    values="Count",
    title="Transaction Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# Transaction table
st.subheader("Transaction Records")

st.dataframe(df, use_container_width=True)

# Graph visualization
st.subheader("Money Flow Network")

graph_path = "data/transaction_graph.html"

if os.path.exists(graph_path):
    with open(graph_path, "r", encoding="utf-8") as file:
        html = file.read()

    st.components.v1.html(html, height=650, scrolling=True)
else:
    st.warning("Generate the transaction graph first.")

# Alerts
st.subheader("Suspicious Transaction Alerts")

alerts = df[df["is_suspicious"] == 1]

st.dataframe(alerts, use_container_width=True)

st.success("MuleGuard dashboard loaded successfully!")
