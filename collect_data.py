import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
from collections import Counter
from landmark_utils import normalize_landmarks

print("Starting Sign2Sign Data Collection...")
print("Loading MediaPipe...")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("MediaPipe loaded successfully!")

if not os.path.exists('data'):
    os.makedirs('data')
    print("Created 'data' folder")


def load_existing_data():
    """Load previously collected data so new gestures are appended, not overwritten."""
    if os.path.exists('data/gesture_data.pkl'):
        with open('data/gesture_data.pkl', 'rb') as f:
            data_dict = pickle.load(f)
        print(f"Loaded existing data: {len(data_dict['labels'])} samples")
        return data_dict['data'], data_dict['labels']
    else:
        print("No existing data found. Starting fresh.")
        return [], []


# Load existing data into memory at startup
data, labels = load_existing_data()


def collect_gesture(gesture_name, num_samples=300):
    global data, labels

    print(f"\n{'='*50}")
    print(f"Collecting  : {gesture_name}")
    print(f"Target      : {num_samples} samples")
    print(f"Capture rate: every 4th frame (reduces temporal leakage)")
    print(f"{'='*50}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam! Trying backup...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("ERROR: No camera found!")
            return

    print("Camera opened!")
    print("\nINSTRUCTIONS:")
    print("1. Click on the camera window first")
    print("2. Press 'S' to START recording")
    print("3. Vary angle, distance, and hand tilt while recording")
    print("4. Press 'S' to STOP | 'Q' to quit\n")

    recording = False
    count = 0
    frame_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        hand_found = False

        # Check both hand landmarks and handedness classification
        if results.multi_hand_landmarks and results.multi_handedness:
            hand_found = True
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
            )

            raw_list = []
            for lm in hand_landmarks.landmark:
                raw_list.extend([lm.x, lm.y, lm.z])

            if recording and len(raw_list) == 63:
                frame_counter += 1
                if frame_counter % 4 == 0:
                    sample = raw_list.copy()

                    # Invert X for left hand to preserve handedness symmetry
                    if handedness == 'Left':
                        for i in range(0, 63, 3):
                            sample[i] = -sample[i]

                    normalized = normalize_landmarks(sample)
                    data.append(normalized)
                    labels.append(gesture_name)
                    count += 1
                    print(f"Sample {count}/{num_samples}", end='\r')

                    if count >= num_samples:
                        recording = False
                        print(f"\n\nDone! Collected {count} samples for '{gesture_name}'")

        # UI Overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 130), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        cv2.putText(frame, f"Gesture: {gesture_name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if recording:
            cv2.putText(frame, "RECORDING - Move your hand!", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Sample: {count}/{num_samples}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "READY - Press S to Start", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        hand_color = (0, 255, 0) if hand_found else (0, 0, 255)
        hand_text = "Hand Detected" if hand_found else "No Hand"
        cv2.putText(frame, hand_text, (frame.shape[1] - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, hand_color, 2)

        cv2.putText(frame, "S: Start/Stop   Q: Quit", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Sign2Sign - Data Collection', frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('s'), ord('S')):
            recording = not recording
            if recording:
                count = 0
                frame_counter = 0
                print("\nRecording STARTED! Vary angle, distance, and tilt...")
            else:
                print(f"\nStopped. Session samples: {count}")

        elif key in (ord('q'), ord('Q'), 27):
            if recording:
                print(f"\nStopped. Session samples: {count}")
            print("\nClosing camera...")
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    # Persist accumulated samples
    if len(data) > 0:
        data_dict = {'data': data, 'labels': labels}
        with open('data/gesture_data.pkl', 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"\nSaved! Total samples in dataset: {len(labels)}")

    return count


def view_data():
    if os.path.exists('data/gesture_data.pkl'):
        with open('data/gesture_data.pkl', 'rb') as f:
            data_dict = pickle.load(f)
        counts = Counter(data_dict['labels'])
        print(f"\nTotal samples: {len(data_dict['labels'])}")
        print("\nSamples per gesture:")
        for gesture, cnt in sorted(counts.items()):
            bar = '|' * (cnt // 10)
            print(f"  {gesture:<15}: {cnt:>4}  {bar}")
    else:
        print("\nNo data collected yet!")


def main():
    gestures = [
        'good', 'hello', 'help', 'no',
        'sorry', 'thank_you', 'water', 'yes'
    ]

    print("\n" + "=" * 50)
    print("   SIGN2SIGN - Data Collection")
    print("=" * 50)

    while True:
        print("\n1. Collect gesture\n2. View data\n3. Exit")
        choice = input("Choice (1-3): ").strip()

        if choice == '1':
            print("\nGestures:")
            for i, g in enumerate(gestures, 1):
                print(f"  {i}. {g}")
            print(f"  {len(gestures)+1}. Custom gesture")

            try:
                idx = int(input("\nSelect number: ").strip()) - 1
                if 0 <= idx < len(gestures):
                    name = gestures[idx]
                elif idx == len(gestures):
                    name = input("Custom name: ").strip().lower().replace(' ', '_')
                    if not name:
                        print("Invalid name!")
                        continue
                else:
                    print("Invalid choice!")
                    continue

                n = input("Samples (default 300): ").strip()
                collect_gesture(name, int(n) if n else 300)

            except (ValueError, Exception) as e:
                print(f"Error: {e}")

        elif choice == '2':
            view_data()
        elif choice == '3':
            print("\nGoodbye!")
            break
        else:
            print("Enter 1, 2, or 3.")


if __name__ == "__main__":
    main()