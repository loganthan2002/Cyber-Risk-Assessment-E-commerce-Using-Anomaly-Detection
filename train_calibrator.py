import os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import load_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from utils.preprocessing import preprocess

# Load data
df = pd.read_csv("data/Fraudulent_E-Commerce_Transaction_Data_2.csv")
y = df["Is Fraudulent"].values

# IMPORTANT: use SAME encoders & scaler from training
X, _, _ = preprocess(df, fit=True)

# Load anomaly models
iforest = joblib.load("models/isolation_forest.pkl")
autoencoder = load_model("models/autoencoder.h5")

# Generate anomaly scores
if_score = -iforest.decision_function(X)
ae_score = np.mean((X - autoencoder.predict(X, verbose=0))**2, axis=1)

# Normalize
if_score = (if_score - if_score.min()) / (if_score.max() - if_score.min())
ae_score = (ae_score - ae_score.min()) / (ae_score.max() - ae_score.min())

# Stack scores
Z = np.column_stack([if_score, ae_score])

# Train supervised calibrator
clf = LogisticRegression(class_weight="balanced", max_iter=1000)
clf.fit(Z, y)

joblib.dump(clf, "models/risk_calibrator.pkl")
print("✅ Supervised risk calibrator trained")
