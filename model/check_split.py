import pandas as pd

files = {
    "TRAINING": "data/external/train.csv",
    "TESTING": "data/external/test.csv"
}

for name, path in files.items():
    total = 0
    suspicious = 0

    for chunk in pd.read_csv(
        path, usecols=["Is Laundering"], chunksize=500000
    ):
        total += len(chunk)
        suspicious += (chunk["Is Laundering"] == 1).sum()

    normal = total - suspicious
    percentage = suspicious / total * 100

    print(f"\n===== {name} DATA =====")
    print("Total transactions:", total)
    print("Normal transactions:", normal)
    print("Suspicious transactions:", suspicious)
    print(f"Suspicious percentage: {percentage:.4f}%")

