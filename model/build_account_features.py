import time
import numpy as np
import pandas as pd

DATA_PATH = "data/external/li_medium.csv"
OUT_PATH = "data/external/account_features.npy"
CHUNK_SIZE = 200_000
COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1"]
START = pd.Timestamp("2022-09-01")


def make_keys(bank, acct):
    # Turn "bank + account" into one number, so lookups are fast
    return pd.util.hash_array((bank + "_" + acct).to_numpy(dtype=object))


def empty_state():
    return pd.Series(dtype="float64", index=pd.Index([], dtype="uint64"))


out_counts = empty_state()   # transfers sent so far, per account
in_counts = empty_state()    # transfers received so far, per account
last_in = empty_state()      # time (hours) of last received transfer

all_feats = []
prev_end = -1.0
order_violations = 0
t0 = time.time()

reader = pd.read_csv(DATA_PATH, usecols=COLS, dtype=str, chunksize=CHUNK_SIZE)

for i, chunk in enumerate(reader):
    t = ((pd.to_datetime(chunk["Timestamp"], format="%Y/%m/%d %H:%M") - START)
         .dt.total_seconds() / 3600).to_numpy()

    # Check the file really is in time order
    if t.min() < prev_end or (np.diff(t) < 0).any():
        order_violations += 1
    prev_end = t.max()

    s = make_keys(chunk["From Bank"], chunk["Account"])
    r = make_keys(chunk["To Bank"], chunk["Account.1"])
    s_ser = pd.Series(s)
    r_ser = pd.Series(r)

    # Rows of the same account earlier in this chunk
    s_within = s_ser.groupby(s_ser).cumcount().to_numpy()
    r_within = r_ser.groupby(r_ser).cumcount().to_numpy()

    sender_out = out_counts.reindex(s).fillna(0).to_numpy() + s_within
    sender_in = in_counts.reindex(s).fillna(0).to_numpy()
    receiver_in = in_counts.reindex(r).fillna(0).to_numpy() + r_within
    receiver_out = out_counts.reindex(r).fillna(0).to_numpy()

    last = last_in.reindex(s).to_numpy()
    gap = np.where(np.isnan(last), -1.0, t - last)   # -1 = never received money

    all_feats.append(
        np.column_stack([sender_out, sender_in, receiver_in, receiver_out, gap])
        .astype("float32")
    )

    # Update the history AFTER computing features for this chunk
    out_counts = out_counts.add(s_ser.value_counts(), fill_value=0)
    in_counts = in_counts.add(r_ser.value_counts(), fill_value=0)
    new_last = pd.Series(t).groupby(r).max()
    last_in = new_last.combine_first(last_in)

    if (i + 1) % 10 == 0:
        print(f"Chunk {i + 1} done | {(time.time() - t0) / 60:.1f} min elapsed")

features = np.vstack(all_feats)
np.save(OUT_PATH, features)

print("\nDone.")
print("Feature array shape:", features.shape)
print("Chunks that were out of time order:", order_violations)
print("Saved:", OUT_PATH)