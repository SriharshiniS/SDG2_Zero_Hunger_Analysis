from flask import Flask, request, jsonify
import numpy as np
import pickle
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)

# Load
model_reg = pickle.load(open("model_reg.pkl", "rb"))
model_clf = pickle.load(open("model_clf.pkl", "rb"))
imputer = pickle.load(open("imputer.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("feature_columns.pkl", "rb"))

@app.route("/")
def home():
    return "🚀 API Running"

def preprocess(data):
    values = []
    for f in features:
        if f not in data:
            return f"Missing feature: {f}"
        values.append(float(data[f]))

    arr = np.array(values).reshape(1, -1)
    arr = imputer.transform(arr)
    arr = scaler.transform(arr)
    return arr

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    processed = preprocess(data)
    if isinstance(processed, str):
        return jsonify({"error": processed})

    severity = model_reg.predict(processed)[0]
    risk = model_clf.predict(processed)[0]
    risk_label = "High Risk" if risk == 1 else "Low Risk"

    # 🔥 LOGGING
    log = data.copy()
    log["prediction"] = float(severity)
    log["risk"] = risk_label
    log["timestamp"] = datetime.now()

    os.makedirs("logs", exist_ok=True)
    log_df = pd.DataFrame([log])

    file = "logs/predictions.csv"
    if os.path.exists(file):
        log_df.to_csv(file, mode='a', header=False, index=False)
    else:
        log_df.to_csv(file, index=False)

    return jsonify({
        "food_insecurity_rate_predicted": round(float(severity), 2),
        "food_shortage_risk": risk_label
    })

if __name__ == "__main__":
    app.run(debug=True)