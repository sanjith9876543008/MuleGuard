
import pandas as pd
import networkx as nx

df = pd.read_csv("data/transactions.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

G = nx.from_pandas_edgelist(
    df,
    source="sender",
    target="receiver",
    edge_attr=True,
    create_using=nx.DiGraph()
)

print("\n===== MULEGUARD DETECTION =====\n")

for account in G.nodes():

    incoming = df[df["receiver"] == account]
    outgoing = df[df["sender"] == account]

    received = incoming["amount"].sum()
    sent = outgoing["amount"].sum()

    rapid_inflow = False

    if len(incoming) >= 2:
        times = incoming["timestamp"].sort_values()
        for i in range(len(times) - 1):
            if (times.iloc[i+1] - times.iloc[i]).total_seconds() <= 360:
                rapid_inflow = True

    print("Account:", account)
    print("Received:", received)
    print("Sent:", sent)
    print("Rapid inflow:", rapid_inflow)
    print("----------------------")
