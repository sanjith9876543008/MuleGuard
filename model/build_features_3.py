import time
import numpy as np
import pandas as pd

DATA_PATH = "data/external/li_medium.csv"
FEAT2_PATH = "data/external/account_features2.npy"
OUT_PATH = "data/external/account_features3.npy"
CHUNK_SIZE = 1_000_000
COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Paid"]
START = pd.Timestamp("2022-09-01")
BIG = 100_000   # larger than any timestamp (in minutes): keeps accounts apart in sorted keys

t0 = time.time()


def log(msg):
    print(f"[{(time.time() - t0) / 60:.1f} min] {msg}", flush=True)


# ---- Step 1: read the file in chunks, keep compact numbers ----
t_list, s_list, r_list, paid_list = [], [], [], []
reader = pd.read_csv(
    DATA_PATH, usecols=COLS, chunksize=CHUNK_SIZE,
    dtype={"From Bank": str, "Account": str, "To Bank": str, "Account.1": str},
)
for i, chunk in enumerate(reader):
    ts = pd.to_datetime(chunk["Timestamp"], format="%Y/%m/%d %H:%M")
    t_list.append(((ts - START).dt.total_seconds() // 60).to_numpy().astype("int32"))
    s_list.append(pd.util.hash_array(
        (chunk["From Bank"] + "_" + chunk["Account"]).to_numpy(dtype=object)))
    r_list.append(pd.util.hash_array(
        (chunk["To Bank"] + "_" + chunk["Account.1"]).to_numpy(dtype=object)))
    paid_list.append(chunk["Amount Paid"].to_numpy(dtype="float64"))
    if (i + 1) % 10 == 0:
        log(f"read {(i + 1) * CHUNK_SIZE:,} rows")

t = np.concatenate(t_list)
s = np.concatenate(s_list)
r = np.concatenate(r_list)
paid = np.concatenate(paid_list)
del t_list, s_list, r_list, paid_list
n = len(t)
log(f"read all {n:,} rows")

# ---- Step 2: sort rows by time (stable = ties keep file order) ----
order = np.argsort(t, kind="stable")
t = t[order].astype(np.int64)
assert (np.diff(t) >= 0).all()
assert t.max() < BIG
s = s[order]
r = r[order]
paid = paid[order]
rti = np.asarray(np.load(FEAT2_PATH, mmap_mode="r")[:, 3])[order].astype(np.float64)
assert len(rti) == n, "account_features2.npy has a different number of rows!"
log("sorted by time")

# ---- Step 3: give every account a small integer ID ----
codes, _ = pd.factorize(np.concatenate([s, r]))
del s, r
sc = codes[:n].astype("int32")
rc = codes[n:].astype("int32")
del codes
num_acc = int(max(sc.max(), rc.max())) + 1
log(f"{num_acc:,} distinct accounts")

# ---- Step 4: reverse-direction history (circular flow signal) ----
# Treat A->B and B->A as the same "pair", with a direction flag
fwd = (sc < rc).astype(np.int32)
bwd = (1 - fwd).astype(np.int32)
ukey = np.minimum(sc, rc).astype(np.int64) * num_acc + np.maximum(sc, rc)
df = pd.DataFrame({"u": ukey, "f": fwd, "b": bwd})
del ukey
earlier_fwd = df.groupby("u")["f"].cumsum().to_numpy() - fwd
earlier_bwd = df.groupby("u")["b"].cumsum().to_numpy() - bwd
del df
# if this transfer goes "forward", the reverse ones are the earlier "backward" rows
reverse_prior = np.where(fwd == 1, earlier_bwd, earlier_fwd)
del earlier_fwd, earlier_bwd, fwd, bwd
log("reverse-direction feature done")

# ---- Step 5: window counts and receiver outflow ----
sc64 = sc.astype(np.int64)
rc64 = rc.astype(np.int64)

order_s = np.argsort(sc, kind="stable")      # all sends, grouped by sender, in time order
key_send = sc64[order_s] * BIG + t[order_s]
cum_paid = np.concatenate([[0.0], np.cumsum(paid[order_s])])
del order_s

order_r = np.argsort(rc, kind="stable")      # all receives, grouped by receiver, in time order
key_recv = rc64[order_r] * BIG + t[order_r]
del order_r


def count_window(keys, g, window):
    # number of earlier events of account g within the last `window` minutes
    hi = np.searchsorted(keys, g * BIG + t, side="left")
    lo = np.searchsorted(keys, g * BIG + t - window, side="left")
    return hi - lo


sender_txn_24h = count_window(key_send, sc64, 1440)
sender_txn_1h = count_window(key_send, sc64, 60)
receiver_in_24h = count_window(key_recv, rc64, 1440)
receiver_in_1h = count_window(key_recv, rc64, 60)
receiver_out_24h = count_window(key_send, rc64, 1440)
log("window features done")

hi = np.searchsorted(key_send, rc64 * BIG + t, side="left")
lo = np.searchsorted(key_send, rc64 * BIG, side="left")
receiver_total_out = cum_paid[hi] - cum_paid[lo]
del hi, lo, key_send, key_recv, cum_paid
receiver_out_in_ratio = receiver_total_out / (rti + 1.0)
log("receiver outflow features done")

# ---- Step 6: build the final table and restore original row order ----
feats_sorted = np.column_stack([
    reverse_prior,            # reverse_prior_count
    sender_txn_24h,           # sender_txn_24h
    receiver_in_24h,          # receiver_in_24h
    sender_txn_1h,            # sender_txn_1h
    receiver_in_1h,           # receiver_in_1h
    receiver_total_out,       # receiver_total_out
    receiver_out_24h,         # receiver_out_24h
    receiver_out_in_ratio,    # receiver_out_in_ratio
]).astype("float32")

feats = np.empty_like(feats_sorted)
feats[order] = feats_sorted
np.save(OUT_PATH, feats)

print("\nDone.")
print("Feature array shape:", feats.shape)
print("Rows with earlier reverse-direction transfers:",
      f"{(feats[:, 0] > 0).mean() * 100:.2f}%")
print("Max sender_txn_24h:", int(feats[:, 1].max()),
      "| Max receiver_in_24h:", int(feats[:, 2].max()))
print("Any NaN values:", bool(np.isnan(feats).any()))
print("Saved:", OUT_PATH)