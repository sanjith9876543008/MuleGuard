
import pandas as pd
import random
from datetime import datetime, timedelta

transactions = []

accounts = [f"ACC{i}" for i in range(1, 21)]

start_time = datetime.now()

# Generate normal transactions
for i in range(100):
    sender = random.choice(accounts)
    receiver = random.choice(accounts)

    while receiver == sender:
        receiver = random.choice(accounts)

    transactions.append({
        "transaction_id": f"TXN{i+1}",
        "sender": sender,
        "receiver": receiver,
        "amount": random.randint(100, 5000),
        "timestamp": start_time + timedelta(seconds=i * 10),
        "is_suspicious": 0
    })

# Generate a synthetic suspicious transaction chain
chain = ["ACC21", "ACC22", "ACC23", "ACC24"]

for i in range(len(chain) - 1):
    transactions.append({
        "transaction_id": f"FRAUD{i+1}",
        "sender": chain[i],
        "receiver": chain[i+1],
        "amount": random.randint(4000, 8000),
        "timestamp": start_time + timedelta(seconds=5 * i),
        "is_suspicious": 1
    })

df = pd.DataFrame(transactions)

df.to_csv("data/transactions.csv", index=False)

print("Transaction dataset generated successfully!")
print(df.head())
print("Total transactions:", len(df))
