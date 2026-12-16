from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "external" / "li_medium.csv"

TRAIN_END = "2022-09-14 23:59:59"
TEST_START = "2022-09-15 00:00:00"

print("===== MULEGUARD DATA SPLIT =====")
print("Dataset:", DATA_PATH)
print("Training period: September 1–14, 2022")
print("Testing period: September 15–27, 2022")
print("Original dataset remains unchanged.")
