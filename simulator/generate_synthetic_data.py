
import pandas as pd
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

transactions = []

start_time = datetime(2026, 1, 1)

# --------------------------------
# 1. GENERATE NORMAL TRANSACTIONS
# --------------------------------

accounts = [f"ACC{i:04d}" for i in range(1, 1001)]

for i in range(10000):

    sender = random.choice(accounts)
    receiver = random.choice(accounts)

    while sender == receiver:
        receiver = random.choice(accounts)

    transactions.append({
        "transaction_id": f"NORMAL{i+1}",
        "sender": sender,
        "receiver": receiver,
        "amount": random.randint(50, 5000),
        "timestamp": start_time + timedelta(
            seconds=random.randint(0, 30 * 24 * 3600)
        ),
        "scenario": "normal",
        "is_suspicious": 0
    })


# --------------------------------
# 2. GENERATE SYNTHETIC SUSPICIOUS NETWORKS
# --------------------------------

for group in range(100):

    mule_accounts = [
        f"MULE{group}_{i}" for i in range(6)
    ]

    base_time = start_time + timedelta(
        days=random.randint(0, 25),
        hours=random.randint(0, 23)
    )

    pattern = group % 3

    for j in range(10):

        if pattern == 0:
            # Sequential fund-flow network
            sender = mule_accounts[j % 5]
            receiver = mule_accounts[(j % 5) + 1]
            scenario = "sequential_flow"

        elif pattern == 1:
            # Multiple accounts connected to a central account
            sender = f"MULE{group}_SOURCE{j}"
            receiver = mule_accounts[0]
            scenario = "multiple_incoming"

        else:
            # Synthetic circular transaction network
            sender = mule_accounts[j % 5]
            receiver = mule_accounts[(j + 1) % 5]
            scenario = "circular_flow"

        transactions.append({
            "transaction_id": f"SUSPICIOUS{group}_{j}",
            "sender": sender,
            "receiver": receiver,
            "amount": random.randint(3000, 10000),
            "timestamp": base_time + timedelta(
                seconds=j * random.randint(20, 50)
            ),
            "scenario": scenario,
            "is_suspicious": 1
        })


# --------------------------------
# 3. CREATE DATASET
# --------------------------------

df = pd.DataFrame(transactions)

df = df.sort_values("timestamp").reset_index(drop=True)

# Save dataset
output_path = DATA_DIR / "transactions.csv"

df.to_csv(output_path, index=False)

# --------------------------------
# 4. DISPLAY DATASET INFORMATION
# --------------------------------

print("\n===== MULEGUARD DATASET =====")

print("Total transactions:", len(df))

print("\nTransaction distribution:")
print(df["is_suspicious"].value_counts())

print("\nScenario distribution:")
print(df["scenario"].value_counts())

print("\nDataset saved successfully!")
print("Location:", output_path)
