from flask import Flask, render_template, request
import pandas as pd
import pickle
import os
import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64

app = Flask(__name__)
LOG_FILE = "new_predictions.csv"

# Load models
with open("model/model.pkl", "rb") as f:
    model_data = pickle.load(f)
rf = model_data["rf"]
dt = model_data["dt"]
features = model_data["features"]

def generate_charts():
    if not os.path.exists(LOG_FILE):
        return None, None, None

    df = pd.read_csv(LOG_FILE)
    if df.empty:
        return None, None, None

    # Scatter: Tenure vs MonthlyCharges colored by RF prediction
    fig1, ax1 = plt.subplots(figsize=(6,4))
    colors = df['rf_prediction'].map({0:'green',1:'red'})
    ax1.scatter(df['Tenure'], df['MonthlyCharges'], c=colors, alpha=0.7)
    ax1.set_xlabel("Tenure")
    ax1.set_ylabel("Monthly Charges")
    ax1.set_title("Tenure vs MonthlyCharges (RF Prediction)")
    buf1 = io.BytesIO()
    fig1.tight_layout()
    fig1.savefig(buf1, format='png')
    buf1.seek(0)
    scatter_chart = base64.b64encode(buf1.getvalue()).decode('utf-8')
    plt.close(fig1)

    # Bar chart: RF vs DT counts
    fig2, ax2 = plt.subplots(figsize=(6,4))
    counts = pd.DataFrame({
        'Random Forest': df['rf_prediction'].value_counts(),
        'Decision Tree': df['dt_prediction'].value_counts()
    }).fillna(0)
    counts.plot(kind='bar', ax=ax2, color=['#007BFF','#28a745'])
    ax2.set_title("RF vs DT Prediction Counts")
    ax2.set_xlabel("Churn (0=No,1=Yes)")
    ax2.set_ylabel("Count")
    buf2 = io.BytesIO()
    fig2.tight_layout()
    fig2.savefig(buf2, format='png')
    buf2.seek(0)
    bar_chart = base64.b64encode(buf2.getvalue()).decode('utf-8')
    plt.close(fig2)

    # Pie chart: RF prediction distribution
    fig3, ax3 = plt.subplots(figsize=(4,4))
    df['rf_prediction'].map({0:'No',1:'Yes'}).value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax3, colors=['#28a745','#dc3545'])
    ax3.set_ylabel("")
    ax3.set_title("RF Prediction Distribution")
    buf3 = io.BytesIO()
    fig3.tight_layout()
    fig3.savefig(buf3, format='png')
    buf3.seek(0)
    pie_chart = base64.b64encode(buf3.getvalue()).decode('utf-8')
    plt.close(fig3)

    return scatter_chart, bar_chart, pie_chart

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    scatter_chart = None
    bar_chart = None
    pie_chart = None

    if request.method == "POST":
        try:
            tenure = float(request.form["tenure"])
            monthly = float(request.form["monthly"])
            total = float(request.form["total"])
            contract = int(request.form["contract"])
            payment = int(request.form["payment"])

            X_new = [[tenure, monthly, total, contract, payment]]

            rf_pred = rf.predict(X_new)[0]
            rf_prob = round(rf.predict_proba(X_new)[0][rf_pred]*100,1)

            dt_pred = dt.predict(X_new)[0]
            dt_prob = round(dt.predict_proba(X_new)[0][dt_pred]*100,1)

            final_result = "Customer Will Churn" if rf_pred == 1 else "Customer Will Not Churn"

            result = {
                "rf_pred": "Yes" if rf_pred==1 else "No",
                "rf_prob": rf_prob,
                "dt_pred": "Yes" if dt_pred==1 else "No",
                "dt_prob": dt_prob,
                 "final": final_result
            }

            # Save prediction
            row = pd.DataFrame([{
                "time": datetime.datetime.now(),
                "Tenure": tenure,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
                "Contract": contract,
                "PaymentMethod": payment,
                "rf_prediction": rf_pred,
                "rf_confidence": rf_prob,
                "dt_prediction": dt_pred
            }])
            if os.path.exists(LOG_FILE):
                row.to_csv(LOG_FILE, mode="a", header=False, index=False)
            else:
                row.to_csv(LOG_FILE, index=False)

        except Exception as e:
            result = {"error": str(e)}

    # Generate charts
    
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)