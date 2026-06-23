import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    classification_report
)
from tensorflow.keras.models import load_model

# Load data
df = pd.read_csv("data/creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"].values

# Load models
scaler = joblib.load("models/scaler.pkl")
iforest = joblib.load("models/isolation_forest.pkl")
autoencoder = load_model("models/autoencoder.h5")

# Scale
X_scaled = scaler.transform(X)

# Scores
if_score = -iforest.decision_function(X_scaled)
ae_pred = autoencoder.predict(X_scaled, verbose=0)
ae_score = np.mean((X_scaled - ae_pred) ** 2, axis=1)

# Normalize
if_score = (if_score - if_score.min()) / (if_score.max() - if_score.min())
ae_score = (ae_score - ae_score.min()) / (ae_score.max() - ae_score.min())

final_score = 0.5 * if_score + 0.5 * ae_score

# Metrics
roc = roc_auc_score(y, final_score)

precision, recall, _ = precision_recall_curve(y, final_score)
pr_auc = auc(recall, precision)

print("ROC-AUC :", round(roc, 4))
print("PR-AUC  :", round(pr_auc, 4))
