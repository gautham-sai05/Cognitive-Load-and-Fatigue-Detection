import json
import os
import time
from collections import Counter, deque

import cv2
import numpy as np
import tensorflow as tf

# ===== CONFIG =====
IMG_SIZE = (96, 96)
MODEL_PATH = "model.h5"
CLASS_INDEX_PATH = "class_indices.json"

CONF_THRESHOLD = 0.5
MEDIUM_TO_LOW = 0.8
GAP_THRESHOLD = 0.12

HISTORY = deque(maxlen=10)

COLOR_MAP = {
    "LOW": (0, 255, 0),
    "MEDIUM": (0, 255, 255),
    "HIGH": (0, 0, 255),
    "UNCERTAIN": (200, 200, 200),
    "DISTRACTED": (255, 0, 0),
    "DROWSY": (128, 0, 255),
    "LOOK_AWAY": (0, 165, 255),
    "MOVE CLOSER": (255, 255, 0),
}

# ===== LOAD =====
def load_model_file():
    return tf.keras.models.load_model(MODEL_PATH)

def load_labels():
    if os.path.exists(CLASS_INDEX_PATH):
        with open(CLASS_INDEX_PATH, "r") as f:
            data = json.load(f)
        return {int(v): k.upper() for k, v in data.items()}
    return {0: "HIGH", 1: "LOW", 2: "MEDIUM"}

# ===== PREPROCESS =====
def preprocess(face):
    img = cv2.resize(face, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# ===== STABILITY =====
def get_stable(history):
    if len(history) < 3:
        return None
    return Counter(history).most_common(1)[0][0]

# ===== MAIN =====
def main():
    model = load_model_file()
    label_map = load_labels()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    )

    cap = cv2.VideoCapture(0)

    prev_time = time.time()
    eyes_missing = 0
    look_away_frames = 0
    drowsy_hold = 0

    print("Press ESC to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        label = "DISTRACTED"
        confidence = 0.0

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
            face = frame[y:y+h, x:x+w]

            if w < 80 or h < 80:
                label = "MOVE CLOSER"
            else:
                face_gray = gray[y:y+h, x:x+w]

                # ===== EYES =====
                eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 4)
                eyes_missing = eyes_missing + 1 if len(eyes) == 0 else 0
                if eyes_missing == 0:
                    drowsy_hold = 0

                # ===== LOOK AWAY =====
                frame_w = frame.shape[1]
                center_x = x + w * 0.5

                if center_x < frame_w * 0.25 or center_x > frame_w * 0.75:
                    look_away_frames += 1
                else:
                    look_away_frames = 0

                # ===== MODEL =====
                inp = preprocess(face)
                preds = model.predict(inp, verbose=0)[0]

                confidence = float(np.max(preds))
                idx = int(np.argmax(preds))
                pred_label = label_map.get(idx, "MEDIUM")

                sorted_probs = np.sort(preds)
                gap = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else 1.0

                # ===== DECISION =====
                if eyes_missing >= 3:
                    label = "DROWSY"
                    drowsy_hold = 6

                elif look_away_frames >= 4:
                    label = "LOOK_AWAY"

                elif confidence < CONF_THRESHOLD:
                    label = "UNCERTAIN"

                else:
                    if gap < GAP_THRESHOLD:
                        label = "MEDIUM"

                    elif pred_label == "LOW":
                        label = "LOW"

                    elif pred_label == "MEDIUM":
                        label = "MEDIUM" if confidence >= MEDIUM_TO_LOW else "LOW"

                    elif pred_label == "HIGH":
                        label = "HIGH" if confidence >= 0.85 else "MEDIUM"

                # ===== SMOOTHING =====
                HISTORY.append(label)
                stable = get_stable(HISTORY)
                if stable and drowsy_hold == 0:
                    label = stable

            if drowsy_hold > 0:
                label = "DROWSY"
                drowsy_hold -= 1

            # ===== COLOR BASED ON CONFIDENCE =====
            base_color = COLOR_MAP.get(label, (255,255,255))
            intensity = int(150 + 105 * min(confidence, 1.0))
            color = tuple(min(255, int(c * intensity / 255)) for c in base_color)

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

            cv2.putText(frame,
                        f"{label} ({confidence:.2f})",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2)

        else:
            eyes_missing = 0
            look_away_frames = 0

        # ===== TEXT =====
        text_map = {
            "HIGH": "High Load",
            "MEDIUM": "Focused",
            "LOW": "Relaxed",
            "DROWSY": "Eyes Closed",
            "LOOK_AWAY": "Looking Away",
            "DISTRACTED": "No Face"
        }

        cv2.putText(frame,
                    text_map.get(label, ""),
                    (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255,255,255),
                    2)

        # ===== SYSTEM STATE =====
        cv2.putText(frame,
                    f"State: {label}",
                    (30,90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,255),
                    2)

        # ===== FPS =====
        current = time.time()
        fps = int(1 / (current - prev_time))
        prev_time = current

        cv2.putText(frame,
                    f"FPS: {fps}",
                    (30,120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,255),
                    2)

        cv2.imshow("Cognitive Load Detector", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()