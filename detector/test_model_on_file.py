import librosa
import numpy as np
import tensorflow as tf
import joblib

# Load model and encoder
model = tf.keras.models.load_model("model.h5")
label_encoder = joblib.load("label_encoder.pkl")

# Load a sample sound
file_path = "C:/Users/GIS/Desktop/project/dataset/baby_crying/cry1.wav"  # <-- Put your test .wav here
y, sr = librosa.load(file_path, sr=22050)

# Extract MFCCs
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)

# Predict
if mfcc_mean.shape[1] == 40:
    pred = model.predict(mfcc_mean, verbose=0)
    label = label_encoder.inverse_transform([np.argmax(pred)])[0]
    print(f"🔍 Predicted Class: {label}")
else:
    print("⚠️ MFCC shape is invalid:", mfcc_mean.shape)
