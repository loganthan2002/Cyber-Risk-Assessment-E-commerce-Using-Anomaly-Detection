from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------- LOAD MODELS ----------------
scaler = joblib.load("models/scaler.pkl")
iforest = joblib.load("models/isolation_forest.pkl")
autoencoder = load_model("models/autoencoder.h5", compile=False)

# ---------------- HOME / DASHBOARD ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        try:
            # -------- BUSINESS INPUTS --------
            amount = float(request.form.get("amount"))
            quantity = float(request.form.get("quantity"))
            age = float(request.form.get("age"))
            account_age = float(request.form.get("account_age"))
            hour = float(request.form.get("hour"))

            # -------- DUMMY PCA INPUT (FOR MODEL) --------
            # Model expects 30 numerical values → simulate safe input
            pca_input = np.zeros((1, 30))
            pca_input[0, -1] = amount  # Amount column

            X_scaled = scaler.transform(pca_input)

            # -------- ML SCORES --------
            anomaly_score = -iforest.decision_function(X_scaled)[0]
            recon = autoencoder.predict(X_scaled, verbose=0)
            reconstruction_error = np.mean((X_scaled - recon) ** 2)

            # -------- BASE ML RISK --------
            ml_risk = 0.5 * anomaly_score + 0.5 * reconstruction_error

            # -------- BUSINESS RULE ADJUSTMENT --------
            rule_factor = 1.0

            # Low-risk behavior
            if amount < 1000 and account_age > 365 and 9 <= hour <= 18:
                rule_factor -= 0.3

            # High-risk behavior
            if amount > 10000:
                rule_factor += 0.4
            if account_age < 30:
                rule_factor += 0.3
            if hour < 6 or hour > 23:
                rule_factor += 0.2
            if quantity > 5:
                rule_factor += 0.2

            # -------- FINAL RISK --------
            risk_score = ml_risk * rule_factor
            risk_score = max(0, min(risk_score, 1))

            # -------- RISK LEVEL --------
            if risk_score > 0.7:
                level = "HIGH RISK"
            elif risk_score > 0.4:
                level = "MEDIUM RISK"
            else:
                level = "LOW RISK"

            result = {
                "anomaly": round(float(anomaly_score), 4),
                "reconstruction": round(float(reconstruction_error), 4),
                "risk": round(float(risk_score), 4),
                "level": level
            }

        except Exception as e:
            result = {"level": "ERROR", "risk": str(e)}

    return render_template("dashboard.html", result=result)

# ---------------- API ----------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "amount" not in data:
        return jsonify({"error": "Missing input"}), 400

    amount = float(data["amount"])

    pca_input = np.zeros((1, 30))
    pca_input[0, -1] = amount
    X_scaled = scaler.transform(pca_input)

    anomaly = -iforest.decision_function(X_scaled)[0]
    recon = autoencoder.predict(X_scaled, verbose=0)
    recon_error = np.mean((X_scaled - recon) ** 2)

    risk = 0.5 * anomaly + 0.5 * recon_error
    risk = min(risk, 1.0)

    return jsonify({
        "anomaly_score": round(float(anomaly), 4),
        "reconstruction_error": round(float(recon_error), 4),
        "risk_score": round(float(risk), 4)
    })

if __name__ == "__main__":
    app.run(debug=True)
from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------- LOAD MODELS ----------------
scaler = joblib.load("models/scaler.pkl")
iforest = joblib.load("models/isolation_forest.pkl")
autoencoder = load_model("models/autoencoder.h5")

# ---------------- HOME / DASHBOARD ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        try:
            # -------- BUSINESS INPUTS --------
            amount = float(request.form.get("amount"))
            quantity = float(request.form.get("quantity"))
            age = float(request.form.get("age"))
            account_age = float(request.form.get("account_age"))
            hour = float(request.form.get("hour"))

            # -------- DUMMY PCA INPUT (FOR MODEL) --------
            # Model expects 30 numerical values → simulate safe input
            pca_input = np.zeros((1, 30))
            pca_input[0, -1] = amount  # Amount column

            X_scaled = scaler.transform(pca_input)

            # -------- ML SCORES --------
            anomaly_score = -iforest.decision_function(X_scaled)[0]
            recon = autoencoder.predict(X_scaled, verbose=0)
            reconstruction_error = np.mean((X_scaled - recon) ** 2)

            # -------- BASE ML RISK --------
            ml_risk = 0.5 * anomaly_score + 0.5 * reconstruction_error

            # -------- BUSINESS RULE ADJUSTMENT --------
            rule_factor = 1.0

            # Low-risk behavior
            if amount < 1000 and account_age > 365 and 9 <= hour <= 18:
                rule_factor -= 0.3

            # High-risk behavior
            if amount > 10000:
                rule_factor += 0.4
            if account_age < 30:
                rule_factor += 0.3
            if hour < 6 or hour > 23:
                rule_factor += 0.2
            if quantity > 5:
                rule_factor += 0.2

            # -------- FINAL RISK --------
            risk_score = ml_risk * rule_factor
            risk_score = max(0, min(risk_score, 1))

            # -------- RISK LEVEL --------
            if risk_score > 0.7:
                level = "HIGH RISK"
            elif risk_score > 0.4:
                level = "MEDIUM RISK"
            else:
                level = "LOW RISK"

            result = {
                "anomaly": round(float(anomaly_score), 4),
                "reconstruction": round(float(reconstruction_error), 4),
                "risk": round(float(risk_score), 4),
                "level": level
            }

        except Exception as e:
            result = {"level": "ERROR", "risk": str(e)}

    return render_template("dashboard.html", result=result)

# ---------------- API ----------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "amount" not in data:
        return jsonify({"error": "Missing input"}), 400

    amount = float(data["amount"])

    pca_input = np.zeros((1, 30))
    pca_input[0, -1] = amount
    X_scaled = scaler.transform(pca_input)

    anomaly = -iforest.decision_function(X_scaled)[0]
    recon = autoencoder.predict(X_scaled, verbose=0)
    recon_error = np.mean((X_scaled - recon) ** 2)

    risk = 0.5 * anomaly + 0.5 * recon_error
    risk = min(risk, 1.0)

    return jsonify({
        "anomaly_score": round(float(anomaly), 4),
        "reconstruction_error": round(float(recon_error), 4),
        "risk_score": round(float(risk), 4)
    })

if __name__ == "__main__":
    app.run(debug=True)
