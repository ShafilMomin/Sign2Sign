# Sign2Sign — Real-Time Hand Gesture Recognition

A real-time hand gesture recognition system built with MediaPipe, OpenCV, and TensorFlow/Keras.
It detects a hand through the webcam and classifies static hand poses into 8 sign words.

![Training curves](models/training_history.png)

---

## Features

* Real-time hand landmark detection using MediaPipe (21 landmarks, 63 features)
* Wrist-relative landmark normalization, shared between training and inference
* Custom data-collection tool with frame sampling and left-hand mirroring
* Neural network classifier: 100% accuracy on a random 20% validation split (640 samples)
* Smooth predictions using a rolling window of 10 frames
* Confidence threshold and live FPS display

---

## Gestures and Dataset

* **8 gestures:** good, hello, help, no, sorry, thank_you, water, yes
* **3,200 samples** total (400 per gesture), collected with a webcam
* **Split:** stratified 80/20 (2,560 train / 640 validation)

---

## Project Structure

```
Sign2Sign/
│
├── collect_data.py       # Webcam-based gesture data collection
├── train_model.py        # Model training with EarlyStopping & class weights
├── predict_final.py      # Real-time gesture prediction
├── landmark_utils.py     # Shared normalization utility
├── delete_gesture.py     # Remove a gesture from the dataset
├── requirements.txt      # Python dependencies
│
├── data/
│   └── gesture_data.pkl  # Collected landmark data
│
└── models/
    ├── gesture_model.h5           # Trained Keras model
    ├── gesture_model_labels.pkl   # Label encoder
    └── training_history.png       # Accuracy/loss curves
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1: Collect Gesture Data

```bash
python collect_data.py
```

* Choose a gesture from the menu
* Press `S` to start/stop recording
* Default is 300 samples per run (400 per gesture were used for training)
* Repeat for each gesture class

### Step 2: Train the Model

```bash
python train_model.py
```

* Training stops automatically when validation accuracy stops improving (EarlyStopping)
* Best model is saved via ModelCheckpoint
* Classification report is printed after training

### Step 3: Run Real-Time Prediction

```bash
python predict_final.py
```

* Show your hand to the webcam
* The recognized gesture appears on screen with a confidence score
* Press `Q` to quit

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| MediaPipe | Hand landmark detection (21 points) |
| OpenCV | Webcam capture and frame rendering |
| TensorFlow / Keras | Neural network training and inference |
| NumPy | Landmark normalization and array ops |
| Scikit-learn | Label encoding, train-test split, metrics |
| Matplotlib | Training curves |

---

## Model Architecture

```
Input (63 features: 21 landmarks × 3 coordinates, normalized)
  ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
  ↓
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
  ↓
Dense(64, ReLU) → Dropout(0.2)
  ↓
Dense(8, Softmax)  ← 8 gesture classes
```

Total parameters: ~59.6k.

---

## Key Design Decisions

**Landmark Normalization:** Raw MediaPipe coordinates encode the hand's absolute
position in the frame. Subtracting the wrist position (landmark 0) and scaling by the
maximum absolute value makes the input independent of hand position and roughly
independent of hand size. This was the key fix: accuracy rose from ~12% (near chance
level for 8 classes) to 100% on the validation split.

**Shared preprocessing:** `landmark_utils.py` is used by both data collection and
prediction, so training and live inference see identical inputs.

**Frame sampling:** Data collection saves every 4th frame to reduce near-duplicate samples.

**EarlyStopping:** Training stops when validation accuracy does not improve for 15
consecutive epochs, and the best weights are restored (best epoch: 5 of 20).

**Class Weights:** Computed automatically so that no gesture is under-weighted during training.

---

## Limitations

* **Optimistic accuracy:** the 100% figure comes from a random split of data recorded
  in the same sessions, so near-identical frames can appear in both train and validation.
  Performance on a new person or new lighting is expected to be lower.
* **Static poses only:** the model classifies single frames, so it does not capture motion
  or hand position relative to the body, which many real signs rely on.
* **Single signer** and a single camera setup.

**Future work:** evaluate on unseen signers, add a sequence model (LSTM / 1D-CNN) for
motion-based signs, and add a "none" class for non-gesture hand poses.

---

## Author

Shafil Momin — B.Tech AI & ML Engineering, Final Year
GitHub: [ShafilMomin](https://github.com/ShafilMomin)
