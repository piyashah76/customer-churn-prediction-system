# ============================================
# CUSTOMER CHURN VISUALIZATION PROJECT
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------
# LOAD DATA
# --------------------------------------------
data = pd.read_csv("churn_data.csv")

# Drop ID
if "CustomerID" in data.columns:
    data.drop("CustomerID", axis=1, inplace=True)

# Convert numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data.dropna(inplace=True)

# Encode target
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# Encode categorical
le = LabelEncoder()
for col in data.select_dtypes(include=["object", "string"]).columns:
    data[col] = le.fit_transform(data[col])

X = data.drop("Churn", axis=1)
y = data["Churn"]

# ============================================
# 1️⃣ DECISION TREE
# ============================================
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X, y)

plt.figure(figsize=(18, 8))
plot_tree(dt, feature_names=X.columns,
          class_names=["No Churn", "Churn"],
          filled=True)

plt.title("Decision Tree")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300)
plt.close()   # IMPORTANT

# ============================================
# 2️⃣ RANDOM FOREST FEATURE IMPORTANCE
# ============================================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

plt.figure(figsize=(8, 5))
importances.plot(kind="bar")
plt.title("Random Forest Feature Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("rf_feature_importance.png", dpi=300)
plt.close()   # IMPORTANT

# ============================================
# 3️⃣ SCATTER PLOT
# ============================================
plt.figure(figsize=(7, 5))
sns.scatterplot(x=data["Tenure"],
                y=data["MonthlyCharges"],
                hue=data["Churn"],
                palette="Set1")

plt.title("Tenure vs Monthly Charges")
plt.tight_layout()
plt.savefig("scatter_plot.png", dpi=300)
plt.show()   # Show only last chart

print("All 3 charts saved successfully!")