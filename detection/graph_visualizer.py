
import pandas as pd
import networkx as nx
from pyvis.network import Network

df = pd.read_csv("data/transactions.csv")

G = nx.DiGraph()

for _, row in df.iterrows():
    G.add_edge(
        row["sender"],
        row["receiver"],
        amount=row["amount"]
    )

net = Network(
    height="650px",
    width="100%",
    directed=True,
    bgcolor="#111827",
    font_color="white"
)

for account in G.nodes():

    incoming = df[df["receiver"] == account]
    outgoing = df[df["sender"] == account]

    suspicious = len(incoming) >= 3 and len(outgoing) >= 1

    net.add_node(
        account,
        label=account,
        color="#ef4444" if suspicious else "#22c55e",
        title=f"Received: {incoming['amount'].sum()} | Sent: {outgoing['amount'].sum()}"
    )

for source, target, data in G.edges(data=True):
    net.add_edge(
        source,
        target,
        label=f"Rs. {data['amount']}",
        title=f"Transfer: Rs. {data['amount']}"
    )
net.write_html("data/transaction_graph.html", notebook=False)

print("Graph generated successfully!")
