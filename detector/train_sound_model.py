import os
import numpy as np
import librosa
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Feature extraction
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# Dataset loading
def load_dataset(directories):
    features = []
    labels = []

    for directory in directories:
        for label in os.listdir(directory):
            label_path = os.path.join(directory, label)
            if not os.path.isdir(label_path):
                continue

            for file in os.listdir(label_path):
                if file.endswith(".wav"):
                    try:
                        file_path = os.path.join(label_path, file)
                        mfcc = extract_features(file_path)
                        features.append(mfcc)
                        labels.append(label)
                    except Exception as e:
                        print(f"Error with {file_path}: {e}")
    return np.array(features), np.array(labels)

# Paths to both original and augmented datasets
data_dirs = ["dataset", "augmented_dataset"]
X, y = load_dataset(data_dirs)
# Encode labels
le = LabelEncoder()=
y_encoded = le.fit_transform(y)
y_onehot = to_categorical(y_encoded)
# Save the label encoder
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
# Define the model
model = Sequential([
    Dense(256, activation='relu', input_shape=(40,)),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(np.unique(y)), activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# Train the model
model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))
# Save the model
model.save("model.h5")
print("\n✅ Model trained and saved as model.h5")
