import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import numpy as np # Import numpy for potential NaN handling

# ===========================
# 1️⃣ Load Feature-Engineered Dataset
# ===========================
df = pd.read_csv("feature_engineered_crop_rainfall.csv")
print("✅ Loaded dataset:", df.shape)

# Drop unnecessary columns
# Ensure 'Crop' is not accidentally in drop_cols if it's your target, though it's dropped later
drop_cols = ['Variety', 'Recommended Zone']
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

# Identify and separate features (X) and target (y) early
y = df['Crop'] # Target variable, will be encoded
X = df.drop(columns=['Crop']) # Features

# ===========================
# 1.1 Preprocessing: Handle Missing Values and Encode Categorical Features
# ===========================

# Drop rows where the target 'Crop' is missing (if any, though LabelEncoder will fail if NaNs are present)
y = y.dropna()
X = X.loc[y.index] # Align X with the cleaned y

# Identify categorical and numerical columns in X
categorical_cols_X = X.select_dtypes(include=['object', 'category']).columns
numerical_cols_X = X.select_dtypes(include=np.number).columns

# Handling missing values in numerical columns (e.g., with mean, median, or 0)
# For simplicity, let's fill numerical NaNs with the mean or 0 for now.
# A more robust solution might use IterativeImputer or specific domain knowledge.
for col in numerical_cols_X:
    if X[col].isnull().any():
        X[col] = X[col].fillna(X[col].mean()) # Or .median(), or 0, depending on data distribution

# Handling missing values in categorical columns (e.g., with 'Missing' category or mode)
# For simplicity, let's fill categorical NaNs with a placeholder string 'Missing'
for col in categorical_cols_X:
    if X[col].isnull().any():
        X[col] = X[col].fillna('Missing')


# Encode the target variable 'Crop'
le_crop = LabelEncoder()
y_encoded = le_crop.fit_transform(y)
print(f"✅ Target 'Crop' encoded into {len(le_crop.classes_)} classes.")

# Encode other categorical features in X
# For features with many unique values or where order doesn't matter, OneHotEncoder is often better.
# For features with few unique values and a clear ordinal relationship, LabelEncoder might be okay.
# For 'SUBDIVISION', let's stick with LabelEncoder as you started, assuming it's okay for now.
# For other categorical_cols_X, we'll use OneHotEncoder to avoid introducing artificial ordinality.

# Separate columns for LabelEncoder vs OneHotEncoder
label_encode_cols = ['SUBDIVISION'] # Add other columns if you want them label encoded
onehot_encode_cols = [col for col in categorical_cols_X if col not in label_encode_cols]

# Initialize encoders
le_subdiv = LabelEncoder()
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False) # sparse_output=False for dense array

# Apply LabelEncoder
if 'SUBDIVISION' in X.columns:
    X['SUBDIVISION'] = le_subdiv.fit_transform(X['SUBDIVISION'])
    print("✅ 'SUBDIVISION' encoded.")

# Apply OneHotEncoder to other categorical columns
if onehot_encode_cols:
    X_onehot_encoded = ohe.fit_transform(X[onehot_encode_cols])
    # Create a DataFrame from the one-hot encoded array
    X_onehot_df = pd.DataFrame(X_onehot_encoded, columns=ohe.get_feature_names_out(onehot_encode_cols), index=X.index)
    # Drop original categorical columns and concatenate one-hot encoded ones
    X = X.drop(columns=onehot_encode_cols)
    X = pd.concat([X, X_onehot_df], axis=1)
    print(f"✅ Other categorical features ({onehot_encode_cols}) one-hot encoded.")
else:
    print("No additional categorical features found for one-hot encoding.")


# Now all features in X should be numerical
print(f"Features (X) shape after encoding: {X.shape}")
print(f"X dtypes after encoding:\n{X.dtypes.value_counts()}")


# ===========================
# 2️⃣ Prepare Features and Target
# ===========================
# X is already prepared from the previous steps, y is y_encoded
y = y_encoded

# Scale numerical features
# Apply scaler only after all categorical features are handled.
# Ensure no non-numeric columns remain here.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) # X should now only contain numeric data
print("✅ Features scaled.")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✅ Data split: X_train:{X_train.shape}, X_test:{X_test.shape}")


# ===========================
# 3️⃣ Optimize Model using GridSearchCV
# ===========================
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None], # None means nodes are expanded until all leaves are pure or contain less than min_samples_split samples.
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
print("\n🚀 Starting GridSearchCV for model optimization...")
grid = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy', verbose=2)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("\n✅ Best Parameters:", grid.best_params_)

# ===========================
# 4️⃣ Evaluate the Model
# ===========================
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Optimized Accuracy: {acc*100:.2f}%")
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred, target_names=le_crop.classes_)) # Use target_names for better readability

# ===========================
# 5️⃣ Save Model and Encoders
# ===========================
joblib.dump(best_model, "optimized_crop_model.pkl")
joblib.dump(le_crop, "crop_label_encoder.pkl")
joblib.dump(le_subdiv, "subdivision_label_encoder.pkl") # Save if SUBDIVISION was encoded
joblib.dump(ohe, "one_hot_encoder.pkl") # Save the OneHotEncoder
joblib.dump(scaler, "scaler.pkl")

print("\n💾 Model and encoders saved successfully!")