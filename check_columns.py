import joblib

# Load your scaler
scaler = joblib.load("scaler.pkl")

# Print the columns it was trained on
print(scaler.feature_names_in_)
