import joblib
import tensorflow as tf
from tensorflow.keras.losses import MeanSquaredError
import numpy as np
import pandas as pd
import utils

new_model = None
try:
    new_model = tf.keras.models.load_model("../model/model.h5",
                   custom_objects={ "mse": MeanSquaredError() }
                  )
    scaler = joblib.load('../model/scaler.pkl')
    print("Model and scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model or scaler: {e}")


def project1(df):
    if new_model is None or scaler is None:
        raise ValueError("Model or scaler not loaded properly.")

    pActive = df['pActive'].values
    popularity = df['popularity'].values

    pActive_padded = np.zeros(16)
    popularity_padded = np.zeros(16)

    pActive_padded[:len(pActive)] = pActive
    popularity_padded[:len(popularity)] = np.log1p(df['popularity'].values)  # ← LOG!

    popularity_scaled = scaler.transform(popularity_padded.reshape(1, -1))

    input_vector = np.concatenate([
        pActive_padded.reshape(1, -1),
        popularity_scaled
    ], axis=1)

    prediction = new_model.predict(input_vector, verbose=0).flatten()

    return prediction[:len(pActive)]



df_test = pd.DataFrame({'pActive': [0.8, 0.2], 'popularity': [0.9, 0.4]})
print("Predicted probabilities:", project1(df_test))
print("Actual probabilities:", utils.getProbability(df_test))