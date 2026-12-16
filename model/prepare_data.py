import pandas as pd
import os

source = "data/external/train.csv"
output = "data/external/train_sample.csv"

if os.path.exists(output):
    os.remove(output)

total_normal = 0
total_suspicious = 0
first = True

print("Preparing training sample...")

for i, chunk in enumerate(pd.read_csv(source, chunksize=500000)):

    suspicious = chunk[chunk["Is Laundering"] == 1]
    normal = chunk[chunk["Is Laundering"] == 0]

    normal_sample = normal.sample(
        frac=0.04,
        random_state=42 + i
    )

    selected = pd.concat([suspicious, normal_sample])

    selected.to_csv(
        output,
        mode="a",
        index=False,
        header=first
    )

    first = False
    total_normal += len(normal_sample)
    total_suspicious += len(suspicious)

print("\n===== TRAINING SAMPLE READY =====")
print("Normal:", total_normal)
print("Suspicious:", total_suspicious)
print("Total:", total_normal + total_suspicious)
print("Saved to:", output)
