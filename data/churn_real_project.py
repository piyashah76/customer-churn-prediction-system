# ============================================
# REAL CUSTOMER CHURN PROJECT
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------
# 1. LOAD DATASET (REAL DATASET)
# --------------------------------------------
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Initial Shape:", data.shape)

# --------------------------------------------
# 2. CHECK MISSING VALUES
# --------------------------------------------
print("\nMissing Values BEFORE cleaning:\n")
print(data.isnull().sum())

# --------------------------------------------
# 3. CONVERT TotalCharges (IMPORTANT CLEANING)
# --------------------------------------------
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

print("\nMissing Values AFTER conversion:\n")
print(data.isnull().sum())

# --------------------------------------------
# 4. SHOW ROWS WITH MISSING VALUES
# --------------------------------------------
print("\nRows with missing values:\n")
print(data[data["TotalCharges"].isnull()])

# --------------------------------------------
# 5. REMOVE MISSING VALUES
# --------------------------------------------
data.dropna(inplace=True)

print("\nShape AFTER removing missing values:", data.shape)

# --------------------------------------------
# 6. DROP IRRELEVANT COLUMN
# --------------------------------------------
data.drop("customerID", axis=1, inplace=True)

# --------------------------------------------
# 7. ENCODE TARGET VARIABLE
# --------------------------------------------
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# --------------------------------------------
# 8. ENCODE CATEGORICAL VARIABLES
# --------------------------------------------
le = LabelEncoder()

for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# --------------------------------------------
# 9. DEFINE FEATURES
# --------------------------------------------
X = data.drop("Churn", axis=1)
y = data["Churn"]

# ============================================
# 10. DECISION TREE
# ============================================
dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X, y)

plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=X.columns,
          class_names=["No Churn", "Churn"],
          filled=True)

plt.title("Decision Tree")
plt.savefig("decision_tree.png")
plt.close()

# ============================================
# 11. RANDOM FOREST
# ============================================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

# --------------------------------------------
# PREDICTIONS
# --------------------------------------------
predictions = rf.predict(X)

data["Predicted_Churn"] = predictions

data.to_csv("new_predictions.csv", index=False)

print("Predictions saved in new_predictions.csv")

importance = pd.Series(rf.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10,6))
importance.head(10).plot(kind="bar")
plt.title("Feature Importance")
plt.savefig("rf_importance.png")
plt.close()

# ============================================
# 12. SCATTER PLOT
# ============================================
plt.figure(figsize=(8,6))
sns.scatterplot(x=data["tenure"],
                y=data["MonthlyCharges"],
                hue=data["Churn"])

plt.title("Tenure vs Monthly Charges")
plt.savefig("scatter.png")
plt.show()

print("\nProject Completed Successfully!")