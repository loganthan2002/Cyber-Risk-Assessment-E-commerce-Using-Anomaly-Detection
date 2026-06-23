import os
import sys

# Add project root to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

from utils.preprocessing import preprocess
from models.attention_autoencoder import AttentionAutoencoder


# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("data/Fraudulent_E-Commerce_Transaction_Data_2.csv")

# -----------------------------
# PREPROCESS DATA
# -----------------------------
X, scaler, encoders = preprocess(df, fit=True)

# -----------------------------
# TRAIN ISOLATION FOREST
# -----------------------------
iforest = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
iforest.fit(X)

# -----------------------------
# TRAIN ATTENTION AUTOENCODER
# -----------------------------
ae = AttentionAutoencoder(input_dim=X.shape[1])
ae.train(X)

# -----------------------------
# SAVE MODELS
# -----------------------------
ae.save("models/autoencoder.h5")
joblib.dump(iforest, "models/isolation_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoder.pkl")

print("✅ ALL MODELS SAVED SUCCESSFULLY")
