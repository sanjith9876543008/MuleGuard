import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="MuleGuard", layout="wide")

ALERTS_PATH = Path("data/alerts/alerts.csv")
ACCOUNTS_PATH = Path("data/alerts/accounts.csv")

@st.cache_data
def load():
    alerts = pd.read_csv(ALERTS_PATH)
    acc = pd.read_csv(ACCOUNTS_PATH)
    alerts["date"] = alerts["timestamp"].str[:10]
    return alerts, acc


missing_data = [path for path in (ALERTS_PATH, ACCOUNTS_PATH) if not path.exists()]
if missing_data:
    st.error("Dashboard data is missing. Generate it with the scoring pipeline:")
    st.code(
        "python model/pipeline.py score "
        "--data data/external/li_medium.csv "
        "--model model/mule_model.pkl "
        "--out-dir data/alerts"
    )
    st.stop()


alerts, acc = load()
days = alerts.groupby("date").size().sort_values(ascending=False)
day_list = sorted(days.index)

st.sidebar.title("MuleGuard")
st.sidebar.caption("Mule account alerts for analysts")
day = st.sidebar.selectbox("Day", day_list, index=day_list.index(days.index[0]))
k = st.sidebar.slider("Alerts your team can review (top K)", 25, 2000, 300, step=25)
include_medium = st.sidebar.checkbox("Include Medium-tier alerts", value=False)
demo = st.sidebar.checkbox("Demo mode: show known outcomes", value=True)

st.title("MuleGuard analyst dashboard")
tab1, tab2, tab3, tab4 = st.tabs(["Daily queue", "Accounts to review", "How reliable is this?", "About"])

ALERT_COLS = ["timestamp", "sender", "receiver", "amount_paid", "paid_currency",
              "payment_format", "risk_pct", "tier", "reasons"]
CFG = {"amount_paid": st.column_config.NumberColumn("amount", format="%.2f"),
       "risk_pct": st.column_config.NumberColumn("risk %", format="%.2f")}

# ---------------- Daily queue ----------------
with tab1:
    d = alerts[alerts["date"] == day]
    if not include_medium:
        d = d[d["tier"] == "High"]
    q = d.sort_values("score", ascending=False).head(k).reset_index(drop=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Alerts in your queue", f"{len(q):,}")
    c2.metric("Alerts available this day", f"{len(d):,}")
    if demo and len(q):
        c3.metric("Known real in queue", f"{int(q['is_suspicious'].sum())} ({q['is_suspicious'].mean() * 100:.0f}%)")
    if q.empty:
        st.info("No alerts for this day with the current settings.")
    else:
        show = q[ALERT_COLS].copy()
        show.insert(0, "rank", q.index + 1)
        if demo:
            show["real?"] = q["is_suspicious"].map({1: "yes", 0: "no"})
        st.caption("Click a row to see why it was flagged.")
        ev = st.dataframe(show, hide_index=True, width="stretch", height=380, column_config=CFG,
                          on_select="rerun", selection_mode="single-row")
        if ev.selection.rows:
            r = q.iloc[ev.selection.rows[0]]
            st.subheader(f"{r['sender']}  ->  {r['receiver']}")
            left, right = st.columns(2)
            with left:
                st.markdown("**Why the model flagged this** (leads to check, not proof)")
                for line in str(r["reasons"]).split(" | "):
                    st.markdown(f"- {line}")
            with right:
                st.markdown(f"**Amount:** {r['amount_paid']:,.2f} {r['paid_currency']}")
                st.markdown(f"**Received:** {r['amount_received']:,.2f} {r['received_currency']}")
                st.markdown(f"**Method:** {r['payment_format']}  \n**Time:** {r['timestamp']}")
                st.markdown(f"**Risk:** {r['risk_pct']}% ({r['tier']} tier)")
            st.markdown("**Other alerts on these two accounts**")
            other = alerts[((alerts["sender"].isin([r["sender"], r["receiver"]])) |
                            (alerts["receiver"].isin([r["sender"], r["receiver"]])))
                           & (alerts["row_id"] != r["row_id"])].sort_values("score", ascending=False)
            st.dataframe(other[ALERT_COLS].head(30), hide_index=True, width="stretch", column_config=CFG)

# ---------------- Accounts ----------------
with tab2:
    min_high = st.slider("Minimum High alerts per account", 1, 10, 3)
    a = acc[acc["high_alerts"] >= min_high].sort_values(
        ["high_alerts", "max_risk_pct"], ascending=False).reset_index(drop=True)
    st.caption(f"{len(a):,} accounts with at least {min_high} High alerts. Accounts with 3 or more "
               "were almost always involved in real suspicious activity on the test days.")
    cols = ["account", "high_alerts", "alerts", "max_risk_pct", "as_sender", "as_receiver",
            "first_alert", "last_alert"]
    if demo:
        cols.append("linked_to_suspicious")
    ev2 = st.dataframe(a[cols], hide_index=True, width="stretch", height=380,
                       on_select="rerun", selection_mode="single-row")
    if ev2.selection.rows:
        account = a.iloc[ev2.selection.rows[0]]["account"]
        st.subheader(f"Alerts involving {account}")
        inv = alerts[(alerts["sender"] == account) | (alerts["receiver"] == account)]
        st.dataframe(inv.sort_values("score", ascending=False)[ALERT_COLS],
                     hide_index=True, width="stretch", column_config=CFG)

# ---------------- Reliability ----------------
with tab3:
    st.write("Measured on the test days, data the model never saw. "
             "Alert thresholds were set earlier, on validation days.")
    st.markdown("**By tier**")
    t = alerts.groupby("tier")["is_suspicious"].agg(alerts="count", real="sum")
    t["precision %"] = (t["real"] / t["alerts"] * 100).round(1)
    t["false alarms per catch"] = ((t["alerts"] - t["real"]) / t["real"]).round(1)
    st.dataframe(t, width="stretch")

    st.markdown("**Share of real alerts in the top K of each busy day**")
    busy = days.head(3).index.sort_values()
    rows = []
    for kk in (100, 300, 1000, 2000):
        row = {"top K per day": kk}
        for dd in busy:
            x = alerts[alerts["date"] == dd].sort_values("score", ascending=False).head(kk)
            row[dd] = f"{x['is_suspicious'].mean() * 100:.1f}%"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**Accounts, by number of High alerts**")
    a2 = acc[acc["high_alerts"] > 0].copy()
    a2["High alerts"] = pd.cut(a2["high_alerts"], [0, 1, 2, 4, 10_000], labels=["1", "2", "3-4", "5+"])
    b = a2.groupby("High alerts", observed=True)["linked_to_suspicious"].agg(accounts="count", linked="mean")
    b["linked"] = (b["linked"] * 100).round(1)
    st.dataframe(b.rename(columns={"linked": "% linked to a suspicious transaction"}), width="stretch")

# ---------------- About ----------------
with tab4:
    st.markdown("""
**How to use it**
- Work the daily queue from the top. Pick K to match your team's capacity.
- Review accounts with repeated High alerts first; they were the most reliable.
- Medium-tier alerts are context only. About 1 in 60 was real.

**What the numbers mean**
- The risk % is a rank among validation days (99.9 means the top 0.1%). It is not a probability.
- The reasons show what the model weighed most. They are leads, not proof of laundering.
- The model scores single transactions. It cannot yet see multi-step flows between accounts.

**Limits**
- Built and tested on the synthetic LI-Medium dataset. Results on a real bank's data will differ.
""")