import time
import numpy as np
import pandas as pd

DATA_PATH = "data/external/li_medium.csv"
OUT_PATH = "data/external/account_features4.npy"
EXPECTED_ROWS = 31_251_483
CHUNK_SIZE = 2_000_000
BLOCK = 2_000_000
SHIFT = 1 << 20                      # room for the time (in minutes) inside one int64 key
BASE = pd.Timestamp("2022-09-01")
H1, H24 = 60, 1440                   # window sizes in minutes

FEATURE_NAMES = [
    "sender_in_cnt_1h", "sender_in_cnt_24h", "sender_in_amt_24h",
    "sender_fwd_ratio_24h", "sender_net_flow", "receiver_out_in_amt_24h",
    "sender_age_hours", "receiver_age_hours",
]

t0 = time.time()


def mins():
    return (time.time() - t0) / 60


# ---- Find the two account columns (sender first, receiver second) ----
header = list(pd.read_csv(DATA_PATH, nrows=0).columns)
acct_cols = [c for c in header if c.startswith("Account")]
assert len(acct_cols) == 2, f"Expected 2 account columns, found {acct_cols}. Header: {header}"
SENDER_COL, RECEIVER_COL = acct_cols
print(f"Sender column: {SENDER_COL} | Receiver column: {RECEIVER_COL}")

use = ["Timestamp", SENDER_COL, RECEIVER_COL, "Amount Received", "Amount Paid"]
send_h, recv_h, times, paid, recvd = [], [], [], [], []

print("Reading data...")
for i, chunk in enumerate(pd.read_csv(DATA_PATH, usecols=use, chunksize=CHUNK_SIZE)):
    ts = pd.to_datetime(chunk["Timestamp"], format="%Y/%m/%d %H:%M")
    times.append(((ts - BASE) / pd.Timedelta(minutes=1)).to_numpy().astype(np.int32))
    send_h.append(pd.util.hash_pandas_object(chunk[SENDER_COL].astype(str), index=False).to_numpy())
    recv_h.append(pd.util.hash_pandas_object(chunk[RECEIVER_COL].astype(str), index=False).to_numpy())
    paid.append(chunk["Amount Paid"].to_numpy(dtype=np.float64))
    recvd.append(chunk["Amount Received"].to_numpy(dtype=np.float64))
    if (i + 1) % 5 == 0:
        print(f"  {sum(len(x) for x in times):,} rows read | {mins():.1f} min")

t = np.concatenate(times)
amt_paid = np.concatenate(paid)
amt_recv = np.concatenate(recvd)
del times, paid, recvd
N = len(t)
assert N == EXPECTED_ROWS, f"Row count {N:,} does not match {EXPECTED_ROWS:,}"
assert t.min() >= 0 and t.max() < SHIFT, "Timestamps out of range"

# ---- Turn account names into small integer codes ----
print("Coding accounts...")
all_ids = np.concatenate(send_h + recv_h)
del send_h, recv_h
codes, uniques = pd.factorize(all_ids)
n_acc = len(uniques)
del all_ids, uniques
send_code = codes[:N].astype(np.int64)
recv_code = codes[N:].astype(np.int64)
del codes
print(f"  {n_acc:,} accounts | {mins():.1f} min")

# ---- First time each account appears (for account age) ----
first = np.full(n_acc, np.iinfo(np.int32).max, dtype=np.int32)
np.minimum.at(first, send_code, t)
np.minimum.at(first, recv_code, t)


# ---- Sorted event tables: all events of one account sit together, in time order ----
def build_table(code, amount):
    keys = code * SHIFT + t
    order = np.argsort(keys)
    keys = keys[order]
    prefix = np.zeros(N + 1, dtype=np.float64)
    np.cumsum(amount[order], out=prefix[1:])
    return keys, prefix


print("Building event tables...")
in_keys, in_prefix = build_table(recv_code, amt_recv)     # money received
out_keys, out_prefix = build_table(send_code, amt_paid)   # money sent
print(f"  done | {mins():.1f} min")

# ---- Compute the features, in blocks to save memory ----
ss = np.searchsorted
feats = np.empty((N, 8), dtype=np.float32)

print("Computing features...")
with np.errstate(divide="ignore", invalid="ignore"):
    for start in range(0, N, BLOCK):
        sl = slice(start, min(start + BLOCK, N))
        S = send_code[sl]
        R = recv_code[sl]
        tt = t[sl].astype(np.int64)
        paid_b = amt_paid[sl]

        # sender's recent receipts (only events strictly before this transaction)
        hi = ss(in_keys, S * SHIFT + tt)
        lo1 = ss(in_keys, S * SHIFT + np.maximum(tt - H1, 0))
        lo24 = ss(in_keys, S * SHIFT + np.maximum(tt - H24, 0))
        in24 = np.maximum(in_prefix[hi] - in_prefix[lo24], 0.0)
        feats[sl, 0] = hi - lo1
        feats[sl, 1] = hi - lo24
        feats[sl, 2] = in24
        feats[sl, 3] = np.where(in24 > 0, paid_b / in24, -1.0)

        # sender's net flow: total received minus total sent so far
        acc_in = ss(in_keys, S * SHIFT)
        acc_out = ss(out_keys, S * SHIFT)
        hi_out = ss(out_keys, S * SHIFT + tt)
        total_in = in_prefix[hi] - in_prefix[acc_in]
        total_out = out_prefix[hi_out] - out_prefix[acc_out]
        feats[sl, 4] = total_in - total_out

        # receiver's forwarding ratio over the last 24 hours
        r_hi = R * SHIFT + tt
        r_lo = R * SHIFT + np.maximum(tt - H24, 0)
        r_in = np.maximum(in_prefix[ss(in_keys, r_hi)] - in_prefix[ss(in_keys, r_lo)], 0.0)
        r_out = np.maximum(out_prefix[ss(out_keys, r_hi)] - out_prefix[ss(out_keys, r_lo)], 0.0)
        feats[sl, 5] = np.where(r_in > 0, r_out / r_in, -1.0)

        # account ages in hours
        feats[sl, 6] = (tt - first[S]) / 60.0
        feats[sl, 7] = (tt - first[R]) / 60.0

        print(f"  {sl.stop:,} rows | {mins():.1f} min")

print("\nDone.")
print("Feature array shape:", feats.shape)
print("Any NaN values:", bool(np.isnan(feats).any()))
print(f"Rows where the sender received money in the last 24h: {(feats[:, 1] > 0).mean() * 100:.1f}%")
print(f"Rows where the receiver got money in the last 24h:    {(feats[:, 5] >= 0).mean() * 100:.1f}%")
for j, name in enumerate(FEATURE_NAMES):
    col = feats[:, j]
    print(f"  {name:26s} min {col.min():>16,.2f} | max {col.max():>18,.2f}")

np.save(OUT_PATH, feats)
print("Saved:", OUT_PATH)