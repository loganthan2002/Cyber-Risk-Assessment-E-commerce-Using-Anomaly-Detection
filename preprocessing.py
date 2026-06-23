import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

FEATURE_COLS = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "Payment Method",
    "Product Category",
    "Device Used",
    "Customer Location"
]

CATEGORICAL_COLS = [
    "Payment Method",
    "Product Category",
    "Device Used",
    "Customer Location"
]

NUMERICAL_COLS = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour"
]


def preprocess(df, fit=True, encoder=None, scaler=None):
    df = df.copy()
    X = df[FEATURE_COLS]

    if fit:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
        X[CATEGORICAL_COLS] = encoder.fit_transform(X[CATEGORICAL_COLS])

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        return X_scaled, encoder, scaler

    else:
        X[CATEGORICAL_COLS] = encoder.transform(X[CATEGORICAL_COLS])
        X_scaled = scaler.transform(X)

        return X_scaled
