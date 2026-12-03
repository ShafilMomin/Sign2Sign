import numpy as np


def normalize_landmarks(input_data):
    """
    Normalize hand landmarks to be position and scale invariant.

    Accepts:
        - A MediaPipe hand_landmarks object
        - A flat list/array of 63 floats (21 landmarks x, y, z)

    Returns:
        List of 63 normalized floats
    """
    if hasattr(input_data, 'landmark'):
        coords = []
        for lm in input_data.landmark:
            coords.extend([lm.x, lm.y, lm.z])
    else:
        coords = list(input_data)

    # Step 1: Translate relative to wrist origin (landmark 0)
    wx, wy, wz = coords[0], coords[1], coords[2]
    translated = []
    for i in range(0, 63, 3):
        translated.extend([
            coords[i]     - wx,
            coords[i + 1] - wy,
            coords[i + 2] - wz
        ])

    # Step 2: Scale normalize by max absolute value
    arr = np.array(translated, dtype=np.float32)
    max_val = np.max(np.abs(arr))
    if max_val > 0:
        arr = arr / max_val

    return arr.tolist()