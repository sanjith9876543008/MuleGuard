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


# ---- Step 1: read the file in chunks, keep only compact numbers ----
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
    if (i + 1) % 5 == 0:
        log(f"read {(i + 1) * CHUNK_SIZE:,} rows")

t = np.concatenate(t_list)
s = np.concatenate(s_list)
r = np.concatenate(r_list)
paid = np.concatenate(paid_list)
recv = np.concatenate(recv_list)
del t_list, s_list, r_list, paid_list,