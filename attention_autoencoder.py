import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Multiply
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np

class AttentionAutoencoder:
    def __init__(self, input_dim):
        inp = Input(shape=(input_dim,))
        att = Dense(input_dim, activation="softmax")(inp)
        att_out = Multiply()([inp, att])

        enc = Dense(64, activation="relu")(att_out)
        enc = Dense(32, activation="relu")(enc)

        dec = Dense(64, activation="relu")(enc)
        out = Dense(input_dim, activation="linear")(dec)

        self.model = Model(inp, out)
        self.model.compile(
            optimizer=Adam(0.001),
            loss="mse"
        )

    def train(self, X, epochs=25, batch_size=256):
        self.model.fit(
            X, X,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=1
        )

    def reconstruction_error(self, X):
        pred = self.model.predict(X, verbose=0)
        return np.mean((X - pred) ** 2, axis=1)

    def save(self, path):
        self.model.save(path)
