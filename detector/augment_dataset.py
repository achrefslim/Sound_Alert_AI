import os
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
# --- Augmentation functions ---
def add_noise(data, noise_factor=0.005):
    noise = np.random.randn(len(data))
    return data + noise_factor * noise
def change_volume(data, gain=1.5):
    return data * gain
def shift_time(data, shift_max=0.2):
    shift = np.random.randint(int(len(data) * shift_max))
    return np.roll(data, shift)
def stretch_audio(data, rate=1.1):
    try:
        return librosa.effects.time_stretch(data, rate)
    except:
        return data
def pitch_shift(data, sr, steps=2):
    try:
        return librosa.effects.pitch_shift(data, sr, n_steps=steps)
    except:
        return data
def augment_and_save(file_path, output_dir, sr=22050):
    filename = Path(file_path).stem
    label = Path(file_path).parent.name
    y, sr = librosa.load(file_path, sr=sr)

    print(f"\n🔊 Loaded {file_path} — duration: {len(y)/sr:.2f}s")

    augmentations = [
        ("noise", add_noise(y)),
        ("volume_up", change_volume(y, 1.3)),
        ("volume_down", change_volume(y, 0.7)),
        ("shifted", shift_time(y)),
        ("stretch_fast", stretch_audio(y, 1.2)),
        ("stretch_slow", stretch_audio(y, 0.9)),
        ("pitch_up", pitch_shift(y, sr, 2)),
        ("pitch_down", pitch_shift(y, sr, -2)),
    ]
    for aug_name, aug_data in augmentations:
        if aug_data is None or len(aug_data) < 100:
            print(f"⚠️ Skipping {aug_name} — audio too short or invalid")
            continue

        save_path = os.path.join(output_dir, label, f"{filename}_{aug_name}.wav")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        sf.write(save_path, aug_data, sr)
        print(f"✅ Saved: {save_path}")

# --- Main loop ---

def main():
    input_folder = "dataset"
    output_folder = "augmented_dataset"

    for label_folder in os.listdir(input_folder):
        label_path = os.path.join(input_folder, label_folder)
        if not os.path.isdir(label_path):
            continue

        for file in os.listdir(label_path):
            if file.endswith(".wav"):
                file_path = os.path.join(label_path, file)
                augment_and_save(file_path, output_folder)

    print("\n🎉 All augmentations complete.")

if __name__ == "__main__":
    main()
