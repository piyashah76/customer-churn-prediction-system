# ============================================
# INTERACTIVE CUSTOMER CHURN MODEL (REAL DATA)
# ============================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------
# LOAD DATA
# --------------------------------------------
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# --------------------------------------------
# CLEANING
# --------------------------------------------
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data.dropna(inplace=True)
data.drop("customerID", axis=1, inplace=True)

# --------------------------------------------
# ENCODING
# --------------------------------------------
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

le_dict = {}

for col in data.select_dtypes(include="object").columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# --------------------------------------------
# TRAIN MODEL
# --------------------------------------------
X = data.drop("Churn", axis=1)
y = data["Churn"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

print("\nModel Ready!\n")

# --------------------------------------------
# TAKE USER INPUT
# --------------------------------------------
print("Enter Customer Details:\n")

tenure = int(input("Tenure (months): "))
MonthlyCharges = float(input("Monthly Charges: "))
TotalCharges = float(input("Total Charges: "))

Contract = input("Contract (Month-to-month / One year / Two year): ")
PaymentMethod = input("Payment Method (Electronic check / Mailed check / Bank transfer / Credit card): ")

# --------------------------------------------
# CREATE INPUT DATAFRAME
# --------------------------------------------
input_data = pd.DataFrame({
    "tenure": [tenure],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges],
    "Contract": [Contract],
    "PaymentMethod": [PaymentMethod]
})

# --------------------------------------------
# HANDLE MISSING COLUMNS (IMPORTANT)
# --------------------------------------------
for col in X.columns:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[X.columns]

# --------------------------------------------
# ENCODE INPUT DATA
# --------------------------------------------
for col in le_dict:
    if col in input_data.columns:
        try:
            input_data[col] = le_dict[col].transform(input_data[col])
        except:
            input_data[col] = 0

# --------------------------------------------
# PREDICT
# --------------------------------------------
prediction = model.predict(input_data)

result = "Customer Will Churn" if prediction[0] == 1 else "Customer Will Not Churn"

print("\nPrediction Result:", result)

# --------------------------------------------
# SAVE TO FILE
# --------------------------------------------
input_data["Prediction"] = result

input_data.to_csv("new_predictions.csv", mode='a', header=False, index=False)

print("\nSaved to new_predictions.csv")