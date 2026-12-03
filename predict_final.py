import numpy as np
import cv2
import tensorflow as tf
import pickle
from collections import Counter
import time
import os
import sys
import mediapipe as mp
from landmark_utils import normalize_landmarks

print("=" * 50)
print("SIGN2SIGN - Real-Time Gesture Recognition")
print("=" * 50)

if not os.path.exists('models/gesture_model.h5'):
    print("ERROR: Model not found at models/gesture_model.h5")
    print("Please run train_model.py first.")
    sys.exit(1)

if not os.path.exists('models/gesture_model_labels.pkl'):
    print("ERROR: Label encoder not found.")
    sys.exit(1)

print("\nLoading model...")
model = tf.keras.models.load_model('models/gesture_model.h5')

with open('models/gesture_model_labels.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

print("Model loaded successfully!")
print(f"Gestures: {list(label_encoder.classes_)}")

print("\nInitializing MediaPipe...")
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("MediaPipe ready!")

print("Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam!")
    sys.exit(1)

print("\n" + "=" * 50)
print("READY! Show hand gestures to camera.")
print("Click on the window first, then press 'Q' to quit.")
print("=" * 50 + "\n")

prediction_history = []
prev_time = time.time()
CONFIDENCE_THRESHOLD = 0.75

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 0.001)
    prev_time = curr_time

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_detected = False

    if results.multi_hand_landmarks and results.multi_handedness:
        hand_detected = True
        hand_landmarks = results.multi_hand_landmarks[0]
        handedness = results.multi_handedness[0].classification[0].label

        mp_draw.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
            mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
        )

        raw_list = []
        for lm in hand_landmarks.landmark:
            raw_list.extend([lm.x, lm.y, lm.z])

        if len(raw_list) == 63:
            sample = raw_list.copy()
            if handedness == 'Left':
                for i in range(0, 63, 3):
                    sample[i] = -sample[i]

            landmarks_list = normalize_landmarks(sample)

            input_data = np.array([landmarks_list])
            prediction = model.predict(input_data, verbose=0)
            predicted_class = np.argmax(prediction[0])
            confidence = float(np.max(prediction[0]))
            gesture = label_encoder.inverse_transform([predicted_class])[0]

            prediction_history.append(gesture)
            if len(prediction_history) > 10:
                prediction_history.pop(0)
            smooth_gesture = Counter(prediction_history).most_common(1)[0][0]

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)

            if confidence >= CONFIDENCE_THRESHOLD:
                cv2.putText(frame, f"Gesture: {smooth_gesture.upper()}",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 255, 0), 2)
                conf_color = (0, 255, 0) if confidence > 0.9 else (0, 255, 255)
                cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            conf_color, 2)
            else:
                cv2.putText(frame, "Recognizing...",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 165, 255), 2)

    else:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)
        cv2.putText(frame, "Show your hand to the camera", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        prediction_history.clear()

    cv2.putText(frame, "Q: Quit", (w - 110, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow('Sign2Sign - Gesture Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("\nGoodbye!")