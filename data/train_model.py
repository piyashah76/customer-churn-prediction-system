import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import os

# Load REAL dataset
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Drop unnecessary column
data.drop("customerID", axis=1, inplace=True)

# Convert numeric column
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# Remove missing values
data = data.dropna()

# Encode categorical columns
data["Contract"] = data["Contract"].map({
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
})

data["PaymentMethod"] = data["PaymentMethod"].map({
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 3
})

# Encode target
data["Churn"] = data["Churn"].map({"No":0,"Yes":1})

# Features and target
X = data[["tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaymentMethod"]]
y = data["Churn"]

# Train models
rf = RandomForestClassifier(n_estimators=100, random_state=42)
dt = DecisionTreeClassifier(random_state=42)

rf.fit(X, y)
dt.fit(X, y)

# Save models
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump({
        "rf": rf,
        "dt": dt,
        "features": X.columns.tolist()
    }, f)

print("✅ Models trained with REAL dataset and saved!")
print("Features used:", X.columns.tolist())