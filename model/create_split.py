import pandas as pd

source = "data/external/li_medium.csv"
train_file = "data/external/train.csv"
test_file = "data/external/test.csv"

cutoff = pd.Timestamp("2022/09/14 05:39")

train_count = 0
test_count = 0

for chunk in pd.read_csv(source, chunksize=500000):
    timestamps = pd.to_datetime(
        chunk["Timestamp"], format="%Y/%m/%d %H:%M"
    )

    train = chunk[timestamps <= cutoff]
    test = chunk[timestamps > cutoff]

    if not train.empty:
        train.to_csv(
            train_file, mode="a", index=False,
            header=(train_count == 0)
        )
        train_count += len(train)

    if not test.empty:
        test.to_csv(
            test_file, mode="a", index=False,
            header=(test_count == 0)
        )
        test_count += len(test)

print("\n===== SPLIT COMPLETE =====")
print("Training rows:", train_count)
print("Testing rows:", test_count)
print("Original dataset unchanged.")
