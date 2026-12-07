import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import scipy.io.wavfile as wavfile
import datetime
import os
import time
from collections import deque
from matplotlib.animation import FuncAnimation
from tensorflow_hub import load as hub_load
from plyer import notification
from camera_utils import record_video  
import threading

# === 🔥 Firebase Setup ===
import firebase_admin
from firebase_admin import credentials, db

cred = credentials.Certificate("firebase_key.json")  
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://YOUR-PROJECT-default-rtdb.firebasedatabase.app/' 
})

def send_firebase_alert(label):
    ref = db.reference('alerts')
    timestamp = datetime.datetime.now().isoformat()
    ref.push({
        'label': label,
        'timestamp': timestamp,
        'message': f"{label.upper()} detected!"
    })
    print("📡 Alert sent to Firebase!")

# === Alert function ===
def system_beep():
    print("🔔 ALERT triggered!")
    notification.notify(title='Sound Alert', message='Important sound detected!', timeout=3)

# === Load models ===
print("🔄 Loading models...")

yamnet_model = hub_load('https://tfhub.dev/google/yamnet/1')
class_map_path = tf.keras.utils.get_file('yamnet_class_map.csv',
    'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv')
class_names = [line.strip().split(',')[2] for line in open(class_map_path).readlines()[1:]]

# === Parameters ===
SAMPLE_RATE = 16000
DURATION = 1
N_SAMPLES = SAMPLE_RATE * DURATION
TARGET_CLASSES = ["crying", "baby_crying", "Alarm", "Beep", "clap", "Emergency vehicle"]
CONFIDENCE_THRESHOLD = 0.6
SAVE_AUDIO = False
DETECTION_INTERVAL_SECONDS = 2
ALERT_PAUSE_SECONDS = 10

# === Setup plotting ===
audio_buffer = deque(maxlen=N_SAMPLES)
latest_audio = np.zeros(N_SAMPLES)
fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(10, 6))
fig.suptitle("Real-Time Sound Detection")
waveform_line, = ax_wave.plot(np.zeros(N_SAMPLES))
ax_wave.set_ylim([-1, 1])
ax_wave.set_title("Waveform")
ax_fft.set_title("FFT Spectrum")
fft_x = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLE_RATE)
fft_line, = ax_fft.plot(fft_x, np.zeros_like(fft_x))
ax_fft.set_xlim([0, 8000])
ax_fft.set_ylim([0, 100])
alert_text = ax_fft.text(1000, 90, "", fontsize=16, color='red')

last_detection_time = 0
last_alert_time = 0
pause_detection = False

def save_audio_snippet(audio_data, label):
    if not SAVE_AUDIO:
        return
    os.makedirs("detections", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"detections/{label}_{timestamp}.wav"
    wavfile.write(filename, SAMPLE_RATE, audio_data.astype(np.float32))
    print(f"💾 Saved: {filename}")

def predict_yamnet(audio):
    waveform = tf.convert_to_tensor(audio, dtype=tf.float32)
    scores, _, _ = yamnet_model(waveform)
    mean_scores = tf.reduce_mean(scores, axis=0)
    index = tf.argmax(mean_scores).numpy()
    return class_names[index], mean_scores[index].numpy()

def audio_callback(indata, frames, time_info, status):
    global latest_audio
    if status:
        print("⚠️", status)
    audio = indata[:, 0]
    audio_buffer.extend(audio)
    if len(audio_buffer) == N_SAMPLES:
        latest_audio = np.array(audio_buffer)

def update_plot(frame):
    global last_detection_time, last_alert_time, pause_detection

    if len(audio_buffer) < N_SAMPLES:
        return
    waveform_line.set_ydata(latest_audio)
    fft_vals = np.abs(np.fft.rfft(latest_audio * np.hanning(N_SAMPLES)))
    fft_line.set_ydata(fft_vals)

    current_time = time.time()

    if pause_detection:
        if current_time - last_alert_time < ALERT_PAUSE_SECONDS:
            return
        else:
            pause_detection = False

    if current_time - last_detection_time < DETECTION_INTERVAL_SECONDS:
        return

    last_detection_time = current_time

    yam_label, yam_conf = predict_yamnet(latest_audio)
    label_clean = yam_label.strip().lower()

    print(f"🔊 Detected: {yam_label} ({yam_conf:.2f})")

    match_list = [target.lower() for target in TARGET_CLASSES]
    for target in match_list:
        if target in label_clean and yam_conf > CONFIDENCE_THRESHOLD:
            alert_text.set_text(f" ALERT: {yam_label.upper()}")
            system_beep()
            save_audio_snippet(latest_audio, label_clean)
            send_firebase_alert(yam_label)

            # 🚨 Start camera recording
            camera_thread = threading.Thread(target=record_video, args=(10,), daemon=True)
            camera_thread.start()

            last_alert_time = current_time
            pause_detection = True
            break
    else:
        alert_text.set_text("")

# === Start the stream ===
print("🎧 Listening... Close the window to stop.")
stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE)
ani = FuncAnimation(fig, update_plot, interval=200)
try:
    with stream:
        plt.show()
except Exception as e:
    print("❌ Error during audio stream or plotting:", e)
