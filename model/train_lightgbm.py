import pandas as pd

alerts = pd.read_csv("data/alerts/alerts.csv")
acc = pd.read_csv("data/alerts/accounts.csv")
alerts["date"] = alerts["timestamp"].str[:10]

print("===== Accounts: does 'more High alerts' mean more reliable? =====")
a = acc[acc["high_alerts"] > 0].copy()
a["bucket"] = pd.cut(a["high_alerts"], [0, 1, 2, 4, 10_000], labels=["1", "2", "3-4", "5+"])
t = a.groupby("bucket", observed=True)["linked_to_suspicious"].agg(["count", "mean"])
t["mean"] = (t["mean"] * 100).round(1)
t.columns = ["accounts", "% linked to suspicious"]
print(t.to_string())

print("\n===== Review budget: precision of the top K alerts each day =====")
busy = alerts.groupby("date").size().sort_values(ascending=False).head(3).index.sort_values()
rows = []
for k in (100, 300, 1000, 2000):
    row = {"top K per day": k}
    for d in busy:
        day = alerts[alerts["date"] == d].sort_values("score", ascending=False).head(k)
        row[d] = f"{day['is_suspicious'].mean() * 100:.1f}% ({int(day['is_suspicious'].sum())} real)"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

day_total = alerts.groupby("date")["is_suspicious"].sum()
print("\nReal suspicious transactions among all alerts, per busy day:",
      {d: int(day_total[d]) for d in busy})