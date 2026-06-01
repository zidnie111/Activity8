"""
Step 5 (Bonus): Real-Time Webcam / Video Detection
===================================================
Runs the trained YOLOv8 model on a live webcam feed or a video file.
Press 'q' to quit.
"""

import cv2
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_PATH  = "runs/train/fish_detection/weights/best.pt"
SOURCE      = 0          # 0 = default webcam, or path to a video file
CONF_THRESH = 0.40
IMG_SIZE    = 640
DEVICE      = "cpu"
# ───────────────────────────────────────────────────────────────────────────────


def run_webcam():
    model = YOLO(MODEL_PATH)
    cap   = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        print(f"❌ Could not open source: {SOURCE}")
        return

    print("🎥 Real-time detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results   = model.predict(frame, conf=CONF_THRESH, imgsz=IMG_SIZE,
                                  device=DEVICE, verbose=False)
        annotated = results[0].plot()   # built-in Ultralytics annotation

        cv2.imshow("YOLOv8 — Real-Time Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Detection stopped.")


if __name__ == "__main__":
    run_webcam()
