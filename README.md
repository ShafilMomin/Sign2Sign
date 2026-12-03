# Sign2Sign — Real-Time Sign Language Gesture Recognition

A real-time hand gesture recognition system built with MediaPipe, OpenCV, and TensorFlow/Keras.
The model detects hand gestures through a webcam and classifies them into sign language words.

\---

## Features

* Real-time hand landmark detection using MediaPipe
* Position and scale invariant landmark normalization
* Custom gesture data collection tool
* Neural network classifier with \~95%+ validation accuracy
* Smooth predictions using a rolling window of 10 frames
* Confidence threshold display

\---

## Project Structure

```
sign2sign/
│
├── collect\_data.py       # Webcam-based gesture data collection
├── train\_model.py        # Model training with EarlyStopping \& class weights
├── predict\_final.py      # Real-time gesture prediction
├── landmark\_utils.py     # Shared normalization utility
├── requirements.txt      # Python dependencies
│
├── data/
│   └── gesture\_data.pkl  # Collected landmark data
│
└── models/
    ├── gesture\_model.h5           # Trained Keras model
    ├── gesture\_model\_labels.pkl   # Label encoder
    └── training\_history.png       # Accuracy/loss curves
```

\---

## Installation

```bash
pip install -r requirements.txt
```

\---

## Usage

### Step 1: Collect Gesture Data

```bash
python collect\_data.py
```

* Choose a gesture from the menu
* Press `S` to start/stop recording
* Aim for 400 samples per gesture
* Repeat for each gesture class

### Step 2: Train the Model

```bash
python train\_model.py
```

* Training automatically stops when validation accuracy stops improving (EarlyStopping)
* Best model is saved automatically via ModelCheckpoint
* Classification report is printed after training

### Step 3: Run Real-Time Prediction

```bash
python predict\_final.py
```

* Show your hand to the webcam
* Recognized gesture appears on screen with confidence score
* Press `Q` to quit

\---

## Tech Stack

|Tool|Purpose|
|-|-|
|MediaPipe|Hand landmark detection (21 points)|
|OpenCV|Webcam capture and frame rendering|
|TensorFlow / Keras|Neural network training and inference|
|NumPy|Landmark normalization and array ops|
|Scikit-learn|Label encoding, train-test split, metrics|

\---

## Model Architecture

```
Input (63 features: 21 landmarks × 3 coordinates, normalized)
  ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
  ↓
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
  ↓
Dense(64,  ReLU) → Dropout(0.2)
  ↓
Dense(N, Softmax)  ← N = number of gesture classes
```

\---

## Key Design Decisions

**Landmark Normalization:** Raw MediaPipe coordinates encode the hand's
absolute position in the frame. Subtracting the wrist position (landmark 0)
and normalizing by max absolute value makes the model invariant to hand
position and scale — the primary fix that improved accuracy from \~12% to 95%+.

**EarlyStopping:** Training stops when validation accuracy plateaus for 15
consecutive epochs, preventing overfitting and saving training time.

**Class Weights:** Computed automatically to handle imbalanced gesture classes,
ensuring underrepresented gestures are not ignored during training.

\---

## Author

Shafil — B.Tech AI \& ML Engineering, Final Year
GitHub: \[your-github-username]

