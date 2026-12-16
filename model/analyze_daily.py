import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "external" / "li_medium.csv"

daily = {}

print("Analysing daily transaction distribution...")

for chunk in pd.read_csv(
    DATA_PATH,
    usecols=["Timestamp", "Is Laundering"],
    chunksize=500_000
):
    chunk["Timestamp"] = pd.to_datetime(
        chunk["Timestamp"],
        format="%Y/%m/%d %H:%M",
        errors="coerce"
    )

    chunk["Is Laundering"] = pd.to_numeric(
        chunk["Is Laundering"],
        errors="coerce"
    )

    chunk = chunk.dropna(subset=["Timestamp", "Is Laundering"])
    chunk["Date"] = chunk["Timestamp"].dt.strftime("%Y-%m-%d")

    grouped = chunk.groupby("Date")["Is Laundering"].agg(
        transactions="count",
        laundering="sum"
    )

    for date, row in grouped.iterrows():
        if date not in daily:
            daily[date] = [0, 0]

        daily[date][0] += int(row["transactions"])
        daily[date][1] += int(row["laundering"])

print("\n===== DAILY TRANSACTION DISTRIBUTION =====")
print(f"{'Date':<15}{'Transactions':>18}{'Laundering':>16}")

for date in sorted(daily):
    print(
        f"{date:<15}"
        f"{daily[date][0]:>18,}"
        f"{daily[date][1]:>16,}"
    )

print("\n===== ANALYSIS COMPLETE =====")
