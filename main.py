
import pandas as pd
from detection.risk_engine import calculate_risk, risk_level

df = pd.read_csv("data/transactions.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("\n========== MULEGUARD RISK REPORT ==========\n")

for account in sorted(set(df["sender"]) | set(df["receiver"])):

    incoming = df[df["receiver"] == account]
    outgoing = df[df["sender"] == account]

    received = incoming["amount"].sum()
    sent = outgoing["amount"].sum()

    rapid = False

    times = incoming["timestamp"].sort_values()

    if len(times) >= 2:
        differences = times.diff().dt.total_seconds()
        rapid = differences.le(360).any()

    score, reasons = calculate_risk(
        len(incoming),
        len(outgoing),
        rapid,
        received,
        sent
    )

    print("Account:", account)
    print("Risk Score:", score)
    print("Decision:", risk_level(score))
    print("Reasons:", reasons if reasons else ["No rule triggered"])
    print("------------------------------------------")
