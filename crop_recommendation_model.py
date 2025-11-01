import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Load feature-engineered data
df = pd.read_csv(r"C:\ML Projects\Project-Data\feature_engineered_crop_rainfall.csv")

print("✅ Loaded Feature-Engineered Dataset")
print("Shape:", df.shape)

# Select rainfall columns (features)
rainfall_features = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC','ANNUAL','JF','MAM','JJAS','OND']
available_features = [col for col in rainfall_features if col in df.columns]

# Target column: Crop
target = 'Crop'

# Encode target (convert crop names to numbers)
label_encoder = LabelEncoder()
df[target] = label_encoder.fit_transform(df[target])

# Split data
X = df[available_features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {acc*100:.2f}%")

print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Save the model and encoder
import joblib
joblib.dump(model, r"C:\ML Projects\Project-Data\crop_recommendation_model.pkl")
joblib.dump(label_encoder, r"C:\ML Projects\Project-Data\label_encoder.pkl")

print("\n✅ Model and Label Encoder Saved Successfully!")
print("💾 Model Path: C:\\ML Projects\\Project-Data\\crop_recommendation_model.pkl")
