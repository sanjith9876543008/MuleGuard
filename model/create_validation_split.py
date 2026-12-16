import pandas as pd
import os

TRAIN_PATH = "data/external/train.csv"
FIT_OUT = "data/external/train_fit.csv"
VALID_OUT = "data/external/valid.csv"

# Last ~2 days of the training period become validation
VALID_CUTOFF = "2022/09/12 05:39"
NORMAL_FRACTION = 0.04   # keep 4% of normal rows in the fit part only
CHUNK_SIZE = 1_000_000

for p in (FIT_OUT, VALID_OUT):
    if os.path.exists(p):
        os.remove(p)

stats = {"fit_normal": 0, "fit_susp": 0, "valid_normal": 0, "valid_susp": 0}
first_fit = True
first_valid = True

for i, chunk in enumerate(pd.read_csv(TRAIN_PATH, chunksize=CHUNK_SIZE)):
    # Timestamps look like "2022/09/12 05:39", so text comparison works in time order
    is_valid = chunk["Timestamp"] >= VALID_CUTOFF

    valid_part = chunk[is_valid]
    fit_part = chunk[~is_valid]

    # Fit part: keep all suspicious, sample only the normal rows
    fit_susp = fit_part[fit_part["Is Laundering"] == 1]
    fit_norm = fit_part[fit_part["Is Laundering"] == 0].sample(
        frac=NORMAL_FRACTION, random_state=42
    )
    fit_part = pd.concat([fit_susp, fit_norm])

    fit_part.to_csv(FIT_OUT, mode="a", header=first_fit, index=False)
    valid_part.to_csv(VALID_OUT, mode="a", header=first_valid, index=False)
    first_fit = False
    first_valid = False

    stats["fit_susp"] += len(fit_susp)
    stats["fit_normal"] += len(fit_norm)
    stats["valid_susp"] += int((valid_part["Is Laundering"] == 1).sum())
    stats["valid_normal"] += int((valid_part["Is Laundering"] == 0).sum())

    print(f"Processed chunk {i + 1}")

print("\nDone.")
print("Fit   -> normal:", stats["fit_normal"], "| suspicious:", stats["fit_susp"])
print("Valid -> normal:", stats["valid_normal"], "| suspicious:", stats["valid_susp"])