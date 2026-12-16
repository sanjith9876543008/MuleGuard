import pandas as pd

df = pd.read_csv("data/external/train.csv", nrows=5)

print("\n===== DATASET COLUMNS =====")
for column in df.columns:
    print("-", column)

print("\n===== SAMPLE TRANSACTIONS =====")
print(df.head().to_string(index=False))
