import os, sys
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from utils.preprocessing import preprocess
from models.attention_autoencoder import AttentionAutoencoder

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/Fraudulent_E-Commerce_Transaction_Data_2.csv")

X_raw = df.drop(columns=["Is Fraudulent"])
y = df["Is Fraudulent"].values

# -----------------------------
# TRAIN–TEST SPLIT (IEEE RULE)
# -----------------------------
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# PREPROCESS (FIT ON TRAIN ONLY)
# -----------------------------
X_train, encoder, scaler = preprocess(
    X_train_raw, fit=True
)

X_test = preprocess(
    X_test_raw, fit=False, encoder=encoder, scaler=scaler
)

# -----------------------------
# TRAIN ANOMALY MODELS (NORMAL ONLY)
# -----------------------------
X_train_normal = X_train[y_train == 0]

iforest = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
iforest.fit(X_train_normal)

ae = AttentionAutoencoder(input_dim=X_train.shape[1])
ae.train(X_train_normal)

# -----------------------------
# ANOMALY SCORES
# -----------------------------
def scores(X):
    if_s = -iforest.decision_function(X)
    ae_s = ae.reconstruction_error(X)
    return if_s, ae_s

if_tr, ae_tr = scores(X_train)
if_te, ae_te = scores(X_test)

# Normalize using TRAIN statistics
if_min, if_max = if_tr.min(), if_tr.max()
ae_min, ae_max = ae_tr.min(), ae_tr.max()

if_tr = (if_tr - if_min) / (if_max - if_min + 1e-8)
ae_tr = (ae_tr - ae_min) / (ae_max - ae_min + 1e-8)

if_te = (if_te - if_min) / (if_max - if_min + 1e-8)
ae_te = (ae_te - ae_min) / (ae_max - ae_min + 1e-8)

Z_train = np.column_stack([if_tr, ae_tr])
Z_test = np.column_stack([if_te, ae_te])

# -----------------------------
# SUPERVISED CALIBRATOR (KEY)
# -----------------------------
clf = LogisticRegression(
    class_weight="balanced",
    max_iter=2000
)
clf.fit(Z_train, y_train)

# -----------------------------
# SAVE EVERYTHING
# -----------------------------
joblib.dump(iforest, "models/isolation_forest.pkl")
joblib.dump(clf, "models/risk_calibrator.pkl")
joblib.dump(encoder, "models/encoder.pkl")
joblib.dump(scaler, "models/scaler.pkl")
ae.save("models/autoencoder.h5")

print("✅ IEEE hybrid model trained successfully")
