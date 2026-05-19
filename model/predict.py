import pickle
import numpy as np

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# IMPORTANT: order must match training features
# Example order:
# tenure, MonthlyCharges, TotalCharges, Contract, PaymentMethod, SeniorCitizen

new_customer = np.array([[6, 75, 450, 2, 1, 0]])

prediction = model.predict(new_customer)

print("\nPrediction Result:")
if prediction[0] == 1:
    print("Customer WILL churn")
else:
    print("Customer will NOT churn")