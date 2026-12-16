
import pandas as pd
import joblib

# Load trained model
model = joblib.load("data/muleguard_model.pkl")

# New transaction details
new_transaction = pd.DataFrame([{
    "amount": 7500,
    "sender_activity": 5,
    "receiver_activity": 8
}])

# Predict risk
prediction = model.predict(new_transaction)[0]
probability = model.predict_proba(new_transaction)[0][1]

print("\n===== MULEGUARD PREDICTION =====")

print("Transaction Amount: Rs. 7500")
print("Fraud Probability:", round(probability * 100, 2), "%")

if prediction == 1:
    print("Result: SUSPICIOUS")
else:
    print("Result: NORMAL")
