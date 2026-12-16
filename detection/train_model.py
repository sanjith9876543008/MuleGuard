
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"
MODEL_PATH = BASE_DIR / "data" / "muleguard_model.pkl"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Create account activity features
incoming = df.groupby("receiver").size()
outgoing = df.groupby("sender").size()

df["sender_activity"] = df["sender"].map(outgoing).fillna(0)
df["receiver_activity"] = df["receiver"].map(incoming).fillna(0)

# Encode scenario for analysis only
# Do not use scenario as a model feature.
features = [
    "amount",
    "sender_activity",
    "receiver_activity"
]

X = df[features]
y = df["is_suspicious"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\n===== MULEGUARD MODEL RESULTS =====")
print(classification_report(y_test, predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, MODEL_PATH)

print("\nModel saved at:", MODEL_PATH)
