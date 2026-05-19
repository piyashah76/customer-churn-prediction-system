# ============================================
# CUSTOMER CHURN MODEL ONLY (NO CHARTS)
# ============================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------
# LOAD DATA
# --------------------------------------------
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Initial Shape:", data.shape)

# --------------------------------------------
# DATA CLEANING
# --------------------------------------------
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

print("\nMissing Values:\n", data.isnull().sum())

data.dropna(inplace=True)

print("\nShape after cleaning:", data.shape)

# --------------------------------------------
# DROP COLUMN
# --------------------------------------------
data.drop("customerID", axis=1, inplace=True)

# --------------------------------------------
# ENCODE DATA
# --------------------------------------------
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

le = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# --------------------------------------------
# FEATURES
# --------------------------------------------
X = data.drop("Churn", axis=1)
y = data["Churn"]

# --------------------------------------------
# MODEL TRAINING
# --------------------------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

print("\nModel Trained Successfully!")

# --------------------------------------------
# PREDICTIONS
# --------------------------------------------
predictions = rf.predict(X)

data["Predicted_Churn"] = predictions

data.to_csv("new_predictions.csv", index=False)

print("\nPredictions saved in new_predictions.csv")