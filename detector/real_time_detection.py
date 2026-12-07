import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
from collections import deque
from matplotlib.animation import FuncAnimation

# === Load model and label encoder ===
model = tf.keras.models.load_model("model.h5")
label_encoder = joblib.load("label_encoder.pkl")

# === Parameters ===
SAMPLE_RATE = 22050
DURATION = 1  # seconds
N_SAMPLES = SAMPLE_RATE * DURATION
N_MFCC = 40
TARGET_CLASSES = ["clap", "baby_crying", "alarm"]  # Add more if needed
CONFIDENCE_THRESHOLD = 0.6

# === Audio buffer ===
audio_buffer = deque(maxlen=N_SAMPLES)
latest_audio = np.zeros(N_SAMPLES)

# === Setup plot ===
fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(10, 6))
fig.suptitle(" Real-Time Sound Detection & Spectrum")

# Waveform
waveform_line, = ax_wave.plot(np.zeros(N_SAMPLES))
ax_wave.set_ylim([-1, 1])
ax_wave.set_title("Audio Signal")
ax_wave.set_ylabel("Amplitude")

# FFT
fft_x = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLE_RATE)
fft_line, = ax_fft.plot(fft_x, np.zeros_like(fft_x))
ax_fft.set_xlim([0, 8000])
ax_fft.set_ylim([0, 100])
ax_fft.set_title("FFT Spectrum")
ax_fft.set_xlabel("Frequency (Hz)")
ax_fft.set_ylabel("Amplitude")

# Text alert
alert_text = ax_fft.text(2000, 90, "", fontsize=14, color='red')

# === Audio callback ===
def audio_callback(indata, frames, time, status):
    global latest_audio
    if status:
        print("⚠️", status)
    audio = indata[:, 0]
    audio_buffer.extend(audio)
    if len(audio_buffer) == N_SAMPLES:
        latest_audio = np.array(audio_buffer)

# === Plot update function ===
prediction_history = deque(maxlen=5)  # History of predictions to smooth out

def update_plot(frame):
    if len(audio_buffer) < N_SAMPLES:
        return

    # Update waveform
    waveform_line.set_ydata(latest_audio)

    # Update FFT
    fft_values = np.abs(np.fft.rfft(latest_audio * np.hanning(N_SAMPLES)))
    fft_line.set_ydata(fft_values)

    # Predict
    mfcc = librosa.feature.mfcc(y=latest_audio.astype(np.float32), sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)  # Normalize MFCC
    mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)

    if mfcc_mean.shape[1] == 40:
        prediction = model.predict(mfcc_mean, verbose=0)[0]
        prediction_history.append(prediction)

        # Averaging predictions over time
        averaged_pred = np.mean(prediction_history, axis=0)
        pred_index = np.argmax(averaged_pred)
        pred_label = label_encoder.inverse_transform([pred_index])[0]
        pred_conf = averaged_pred[pred_index]

        # Display prediction
        if pred_conf > CONFIDENCE_THRESHOLD and pred_label in TARGET_CLASSES:
            alert_text.set_text(f"🔔 Detected: {pred_label.upper()} ({pred_conf:.2f})")
            alert_text.set_color('red')
        else:
            alert_text.set_text("")  # Clear alert if no detection
            alert_text.set_color('black')

# === Run everything ===
stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE)

ani = FuncAnimation(fig, update_plot, interval=200)
print("🎧 Listening... Close the window to stop.")

with stream:
    plt.show()
