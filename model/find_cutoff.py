import pandas as pd

path = "data/external/li_medium.csv"
counts = {}

print("Scanning timestamps...")

for chunk in pd.read_csv(path, usecols=["Timestamp"], chunksize=500000):
    values = chunk["Timestamp"].value_counts()
    for timestamp, count in values.items():
        counts[timestamp] = counts.get(timestamp, 0) + int(count)

total = sum(counts.values())
target = total * 0.80
cumulative = 0

for timestamp, count in sorted(counts.items()):
    cumulative += count
    if cumulative >= target:
        print("\n===== 80/20 SPLIT CUTOFF =====")
        print("Total transactions:", total)
        print("80% target:", int(target))
        print("Cutoff timestamp:", timestamp)
        print("Training transactions:", cumulative)
        print("Testing transactions:", total - cumulative)
        print("Original dataset unchanged.")
        break
