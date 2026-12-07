<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a0b2e,100:f72585&height=170&section=header&text=Sound%20Alert%20AI&fontColor=ffffff&fontSize=48&desc=Real%20time%20sound%20event%20detection%20%2B%20mobile%20alerts&descAlignY=72&animation=fadeIn" width="100%"/>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white) ![YAMNet](https://img.shields.io/badge/YAMNet-audio%20AI-4285F4?style=flat-square) ![librosa](https://img.shields.io/badge/librosa-MFCC-blueviolet?style=flat-square) ![Firebase](https://img.shields.io/badge/Firebase-FFCA28?style=flat-square&logo=firebase&logoColor=black) ![Flutter](https://img.shields.io/badge/Flutter-02569B?style=flat-square&logo=flutter&logoColor=white)

</div>

# Smart Sound Detection with Mobile Alerts

A signal processing and AI project that **listens to a room in real time** and warns a caregiver on their phone when an important sound happens: **a baby crying, an alarm, a beep, a clap or an emergency vehicle**. Useful for deaf or hard of hearing people and for remote home monitoring.

```
 microphone ──► audio frames ──► YAMNet (521 sound classes) / custom MFCC model
                                        │
                     target sound + confidence > threshold
                                        │
             ┌──────────────────────────┼───────────────────────────┐
             ▼                          ▼                           ▼
   desktop notification      audio clip + camera video      Firebase Realtime DB "alerts"
                                                                    │
                                                                    ▼
                                                    Flutter app: live alert list + history
```

## Two detection approaches

| Approach | File | How it works |
|---|---|---|
| **Transfer learning** | `detector/yamnet_detection.py` | Google's pretrained **YAMNet** classifies every frame among 521 AudioSet classes; the target classes trigger an alert, the clip is saved, a short video is recorded and the alert is pushed to Firebase |
| **Custom model** | `detector/train_sound_model.py`, `real_time_detection.py` | **MFCC features** (librosa) + a dense neural network trained on our own recordings, with data augmentation (`augment_dataset.py`: noise, pitch, time shift) |

## Repository structure

| Folder | Content |
|---|---|
| `detector/` | Python: training, augmentation, real time detection (YAMNet and custom model), live waveform plot, camera capture, Firebase alerts |
| `mobile_app/` | Flutter app **Sound Detection Alerts**: listens to the `alerts` node in Firebase and shows each detection live, with a history page |

## Run it

1. `pip install tensorflow tensorflow-hub librosa sounddevice scipy matplotlib plyer opencv-python firebase-admin joblib scikit-learn`
2. Create a Firebase project with a Realtime Database, put your service account key as `detector/firebase_key.json` and your database URL in `yamnet_detection.py` (the key is never committed).
3. `python detector/yamnet_detection.py`
4. Mobile app: add your own `google-services.json` in `mobile_app/android/app/`, then `flutter run`.

> Digital signal processing (TNS) project, ENET'Com Sfax.
