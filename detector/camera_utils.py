# camera_utils.py

import cv2
import os
import datetime

def record_video(duration=10):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not accessible.")
        return

    # ✅ Create the 'recordings' folder if it doesn't exist
    os.makedirs("recordings", exist_ok=True)

    # 🎥 Create a timestamped filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"recordings/crying_{timestamp}.avi"

    # 🧾 Define the codec and create a VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # You can also try 'MJPG' or 'X264'
    out = cv2.VideoWriter(filename, fourcc, 20.0, (640, 480))

    print(f"📹 Recording started... Saving to: {filename}")

    start_time = cv2.getTickCount()
    fps = cap.get(cv2.CAP_PROP_FPS)
    max_frames = int(duration * fps)

    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)  # Save frame to video file
        cv2.imshow("🔴 Recording", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✅ Recording finished and saved.")
