import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import scipy.io.wavfile as wavfile
import datetime
import os
from collections import deque
from matplotlib.animation import FuncAnimation
from tensorflow_hub import load as hub_load

# === Load models ===
print("🔄 Loading models...")
custom_model = tf.keras.models.load_model("model.h5")
label_encoder = joblib.load("label_encoder.pkl")
yamnet_model = hub_load('https://tfhub.dev/google/yamnet/1')
class_map_path = tf.keras.utils.get_file('yamnet_class_map.csv',
                                         'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv')
class_names = [line.strip().split(',')[2] for line in open(class_map_path).readlines()[1:]]

# === Parameters ===
SAMPLE_RATE = 16000
DURATION = 1  # seconds
N_SAMPLES = SAMPLE_RATE * DURATION
N_MFCC = 40
TARGET_CLASSES = ["crying" "baby_crying", "Alarm" , "Beep"]
CONFIDENCE_THRESHOLD = 0.6
SAVE_AUDIO = False  # Set True to save detected snippets

# === Setup plotting ===
audio_buffer = deque(maxlen=N_SAMPLES)
latest_audio = np.zeros(N_SAMPLES)
fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(10, 6))
fig.suptitle("Real-Time Detection")
waveform_line, = ax_wave.plot(np.zeros(N_SAMPLES))
ax_wave.set_ylim([-1, 1])
ax_wave.set_title("Waveform")
ax_fft.set_title("FFT Spectrum")
fft_x = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLE_RATE)
fft_line, = ax_fft.plot(fft_x, np.zeros_like(fft_x))
ax_fft.set_xlim([0, 8000])
ax_fft.set_ylim([0, 100])
alert_text = ax_fft.text(1000, 90, "", fontsize=14, color='red')

# === Save detected audio ===
def save_audio_snippet(audio_data, label):
    if not SAVE_AUDIO:
        return
    os.makedirs("detections", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"detections/{label}_{timestamp}.wav"
    wavfile.write(filename, SAMPLE_RATE, audio_data.astype(np.float32))
    print(f"💾 Saved: {filename}")

# === Predict with custom model ===
def predict_custom_model(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)
    if mfcc_mean.shape[1] != 40:
        return None, 0.0
    pred = custom_model.predict(mfcc_mean, verbose=0)[0]
    index = np.argmax(pred)
    return label_encoder.inverse_transform([index])[0], pred[index]

# === Predict with YAMNet ===
def predict_yamnet(audio):
    waveform = tf.convert_to_tensor(audio, dtype=tf.float32)
    scores, embeddings, spectrogram = yamnet_model(waveform)
    mean_scores = tf.reduce_mean(scores, axis=0)
    index = tf.argmax(mean_scores).numpy()
    return class_names[index], mean_scores[index].numpy()

# === Stream callback ===
def audio_callback(indata, frames, time, status):
    global latest_audio
    if status:
        print("⚠️", status)
    audio = indata[:, 0]
    audio_buffer.extend(audio)
    if len(audio_buffer) == N_SAMPLES:
        latest_audio = np.array(audio_buffer)

# === Update plot and detect ===
def update_plot(frame):
    if len(audio_buffer) < N_SAMPLES:
        return
    waveform_line.set_ydata(latest_audio)
    fft_vals = np.abs(np.fft.rfft(latest_audio * np.hanning(N_SAMPLES)))
    fft_line.set_ydata(fft_vals)

    # Predict with both models
    custom_label, custom_conf = predict_custom_model(latest_audio)
    yam_label, yam_conf = predict_yamnet(latest_audio)

    print(f"🧠 Custom: {custom_label} ({custom_conf:.2f}) | 🤖 YAMNet: {yam_label} ({yam_conf:.2f})")

    detected_label = None

    if yam_conf > 0.7 and yam_label.lower() in TARGET_CLASSES:
        detected_label = yam_label.lower()
    elif custom_conf > CONFIDENCE_THRESHOLD and custom_label in TARGET_CLASSES:
        detected_label = custom_label

    if detected_label:
        alert_text.set_text(f"🔔 {detected_label.upper()} Detected")
        save_audio_snippet(latest_audio, detected_label)
    else:
        alert_text.set_text("")

# === Run ===
print("🎧 Listening... Close the window to stop.")
stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE)
ani = FuncAnimation(fig, update_plot, interval=200)
with stream:
    plt.show()
