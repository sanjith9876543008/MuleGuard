import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "external" / "li_medium.csv"
OUTPUT_PATH = BASE_DIR / "data" / "external" / "suspicious_examples.csv"

columns = [
    "Timestamp", "From Bank", "Account",
    "To Bank", "Account.1", "Amount Received",
    "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format",
    "Is Laundering"
]

earliest = None
latest = None
total_rows = 0
total_laundering = 0
monthly_counts = {}
examples = []

print("Scanning dataset in chunks...")

for chunk in pd.read_csv(
    DATA_PATH,
    usecols=columns,
    chunksize=500_000,
    low_memory=False
):
    total_rows += len(chunk)

    chunk["Timestamp"] = pd.to_datetime(
        chunk["Timestamp"],
        format="%Y/%m/%d %H:%M",
        errors="coerce"
    )

    chunk["Is Laundering"] = pd.to_numeric(
        chunk["Is Laundering"],
        errors="coerce"
    )

    dates = chunk["Timestamp"].dropna()

    if not dates.empty:
        chunk_min = dates.min()
        chunk_max = dates.max()

        earliest = chunk_min if earliest is None else min(earliest, chunk_min)
        latest = chunk_max if latest is None else max(latest, chunk_max)

    suspicious = chunk[chunk["Is Laundering"] == 1].copy()
    total_laundering += len(suspicious)

    monthly = (
        chunk.dropna(subset=["Timestamp"])
        .groupby(chunk["Timestamp"].dt.to_period("M"))["Is Laundering"]
        .agg(["count", "sum"])
    )

    for month, row in monthly.iterrows():
        key = str(month)
        if key not in monthly_counts:
            monthly_counts[key] = [0, 0]
        monthly_counts[key][0] += int(row["count"])
        monthly_counts[key][1] += int(row["sum"])

    if len(examples) < 10 and not suspicious.empty:
        examples.append(suspicious.head(10 - len(examples)))

print("\n===== MULEGUARD TIME ANALYSIS =====")
print("Total transactions:", total_rows)
print("Laundering-labelled:", total_laundering)
print("Earliest transaction:", earliest)
print("Latest transaction:", latest)

print("\n===== MONTHLY DISTRIBUTION =====")
for month, counts in sorted(monthly_counts.items()):
    print(
        month,
        "| Transactions:", counts[0],
        "| Laundering:", counts[1]
    )

if examples:
    result = pd.concat(examples, ignore_index=True)
    result.to_csv(OUTPUT_PATH, index=False)
    print("\nSample laundering records saved to:", OUTPUT_PATH)

print("\n===== ANALYSIS COMPLETE =====")
