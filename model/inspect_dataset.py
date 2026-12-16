import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "external" / "li_medium.csv"

print("\n===== MULEGUARD DATASET INSPECTION =====")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("\n1. Dataset size")
print("Total transactions:", len(df))
print("Total columns:", len(df.columns))

print("\n2. Column names")
print(df.columns.tolist())

print("\n3. Missing values")
print(df.isnull().sum())

print("\n4. Laundering distribution")
print(df["Is Laundering"].value_counts(dropna=False))

print("\n5. Laundering percentages")
print(
    df["Is Laundering"]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)

print("\n6. Unique sender accounts")
print(df["Account"].nunique())

receiver_column = "Account.1" if "Account.1" in df.columns else None

if receiver_column:
    print("\n7. Unique receiver accounts")
    print(df[receiver_column].nunique())

print("\n8. First five transactions")
print(df.head().to_string(index=False))

print("\n===== INSPECTION COMPLETE =====")
