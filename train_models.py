import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

# Load dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Use only NORMAL transactions for training
X_normal = X[y == 0]

# Scale
scaler = StandardScaler()
X_normal_scaled = scaler.fit_transform(X_normal)

# ---------------- Isolation Forest ----------------
iforest = IsolationForest(
    n_estimators=300,
    contamination=0.001,
    random_state=42,
    n_jobs=-1
)
iforest.fit(X_normal_scaled)

# ---------------- Autoencoder ----------------
input_dim = X_normal_scaled.shape[1]
inp = Input(shape=(input_dim,))
enc = Dense(32, activation="relu")(inp)
enc = Dense(16, activation="relu")(enc)
dec = Dense(32, activation="relu")(enc)
out = Dense(input_dim, activation="linear")(dec)

autoencoder = Model(inp, out)
autoencoder.compile(optimizer=Adam(0.001), loss="mse")
autoencoder.fit(
    X_normal_scaled, X_normal_scaled,
    epochs=20,
    batch_size=256,
    validation_split=0.1,
    verbose=1
)

# Save models
os.makedirs("models", exist_ok=True)
joblib.dump(iforest, "models/isolation_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")
autoencoder.save("models/autoencoder.h5")

print("✅ Models trained and saved successfully")
