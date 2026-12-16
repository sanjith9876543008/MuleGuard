import time
import numpy as np
import pandas as pd

DATA_PATH = "data/external/li_medium.csv"
OUT_PATH = "data/external/account_features2.npy"
CHUNK_SIZE = 1_000_000
COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Paid", "Amount Received"]
START = pd.Timestamp("2022-09-01")

t0 = time.time()


def log(msg):
    print(f"[{(time.time() - t0) / 60:.1f} min] {msg}", flush=True)


# ---- Step 1: read the file in chunks, keep compact numbers ----
t_list, s_list, r_list, paid_list, recv_list = [], [], [], [], []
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
    recv_list.append(chunk["Amount Received"].to_numpy(dtype="float64"))
    if (i + 1) % 10 == 0:
        log(f"read {(i + 1) * CHUNK_SIZE:,} rows")

t = np.concatenate(t_list)
s = np.concatenate(s_list)
r = np.concatenate(r_list)
paid = np.concatenate(paid_list)
recv = np.concatenate(recv_list)
del t_list, s_list, r_list, paid_list, recv_list
n = len(t)
log(f"read all {n:,} rows")

# ---- Step 2: sort rows by time (stable = ties keep file order) ----
order = np.argsort(t, kind="stable")
t = t[order]
assert (np.diff(t) >= 0).all()
s = s[order]
r = r[order]
paid = paid[order]
recv = recv[order]
log("sorted by time")

# ---- Step 3: give every account a small integer ID ----
codes, _ = pd.factorize(np.concatenate([s, r]))
del s, r
sc = codes[:n].astype("int32")
rc = codes[n:].astype("int32")
del codes
num_acc = int(max(sc.max(), rc.max())) + 1
log(f"{num_acc:,} distinct accounts")

df = pd.DataFrame({"sc": sc, "rc": rc, "t": t, "paid": paid, "recv": recv})
df["pair"] = sc.astype(np.int64) * num_acc + rc
del sc, rc, t, paid, recv

# ---- Step 4: sender -> receiver pairs ----
pair_prior = df.groupby("pair").cumcount().to_numpy()      # earlier txns of this pair
df["first"] = (pair_prior == 0).astype("int32")            # 1 = first time this pair appears
df = df.drop(columns=["pair"])
log("pair features done")

# ---- Step 5: distinct senders / receivers so far ----
recv_unique_senders = (df.groupby("rc")["first"].cumsum() - df["first"]).to_numpy()
send_unique_receivers = (df.groupby("sc")["first"].cumsum() - df["first"]).to_numpy()
log("unique counts done")

# ---- Step 6: amounts so far ----
sender_cnt = df.groupby("sc").cumcount().to_numpy()
sender_sum = (df.groupby("sc")["paid"].cumsum() - df["paid"]).to_numpy()
recv_cnt = df.groupby("rc").cumcount().to_numpy()
recv_sum = (df.groupby("rc")["recv"].cumsum() - df["recv"]).to_numpy()

with np.errstate(divide="ignore", invalid="ignore"):
    sender_avg = np.where(sender_cnt > 0, sender_sum / sender_cnt, 0.0)
    amount_vs_sender = np.where(sender_avg > 0, df["paid"].to_numpy() / sender_avg, -1.0)
    recv_avg = np.where(recv_cnt > 0, recv_sum / recv_cnt, 0.0)
    amount_vs_receiver = np.where(recv_avg > 0, df["recv"].to_numpy() / recv_avg, -1.0)
log("amount features done")

# ---- Step 7: time gaps (hours) ----
hrs_sender = ((df["t"] - df.groupby("sc")["t"].shift(1)) / 60.0).fillna(-1.0).to_numpy()
hrs_receiver = ((df["t"] - df.groupby("rc")["t"].shift(1)) / 60.0).fillna(-1.0).to_numpy()
log("time-gap features done")

# ---- Step 8: build the final table and restore original row order ----
feats_sorted = np.column_stack([
    recv_unique_senders,     # receiver_unique_senders
    send_unique_receivers,   # sender_unique_receivers
    sender_sum,              # sender_total_out
    recv_sum,                # receiver_total_in
    amount_vs_sender,        # amount_vs_sender_avg
    amount_vs_receiver,      # amount_vs_receiver_avg
    hrs_sender,              # hours_since_sender_sent
    hrs_receiver,            # hours_since_receiver_received
    pair_prior,              # pair_prior_count
]).astype("float32")
del df

feats = np.empty_like(feats_sorted)
feats[order] = feats_sorted
np.save(OUT_PATH, feats)

print("\nDone.")
print("Feature array shape:", feats.shape)
print("Max receiver_unique_senders:", int(feats[:, 0].max()),
      "| Max sender_unique_receivers:", int(feats[:, 1].max()))
print("Rows where sender never sent before:",
      f"{(feats[:, 4] < 0).mean() * 100:.1f}%")
print("Any NaN values:", bool(np.isnan(feats).any()))
print("Saved:", OUT_PATH)