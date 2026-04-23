"""
extract_landmarks.py
====================
Extracts MediaPipe hand landmarks from the ASL Alphabet image dataset.

Uses the new MediaPipe Tasks API (HandLandmarker) instead of the
legacy mp.solutions API.

For each image:
  - Loads with OpenCV → converts to RGB
  - Runs HandLandmarker (IMAGE mode, 1 hand)
  - Flattens the 21 landmarks × 3 coords into a 63-value array
  - Skips images where no hand is detected

Outputs (saved to project root):
  - X.npy  — shape (N, 63)
  - y.npy  — shape (N,)  integer class labels
  - label_map.json — {"0": "A", "1": "B", …}
"""

import os
import json
import cv2
import numpy as np
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Paths ────────────────────────────────────────────────────────────────────
TRAIN_DIR = (
    r"C:\Users\SPODY\OneDrive\Desktop\projects"
    r"\Real-Time Sign Language Translator"
    r"\archive\asl_alphabet_train\asl_alphabet_train"
)
PROJECT_ROOT = (
    r"C:\Users\SPODY\OneDrive\Desktop\projects"
    r"\Real-Time Sign Language Translator"
)
MODEL_PATH = os.path.join(PROJECT_ROOT, "hand_landmarker.task")

# ── MediaPipe HandLandmarker setup ───────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ── Discover class folders ───────────────────────────────────────────────────
class_names = sorted(
    [d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))]
)

label_map = {str(i): name for i, name in enumerate(class_names)}
name_to_label = {name: i for i, name in enumerate(class_names)}

print(f"Found {len(class_names)} classes: {class_names}")

# ── Extract landmarks ───────────────────────────────────────────────────────
all_landmarks = []
all_labels = []
total_skipped = 0
total_processed = 0

for class_name in class_names:
    folder_path = os.path.join(TRAIN_DIR, class_name)
    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    label = name_to_label[class_name]
    skipped = 0

    for img_file in tqdm(image_files, desc=f"[{class_name}]", unit="img"):
        img_path = os.path.join(folder_path, img_file)
        
        # Load image using MediaPipe's Image class
        try:
            mp_image = mp.Image.create_from_file(img_path)
        except Exception:
            skipped += 1
            continue

        # Run detection
        result = landmarker.detect(mp_image)

        if not result.hand_landmarks:
            skipped += 1
            continue

        hand = result.hand_landmarks[0]
        landmarks = []
        for lm in hand:
            landmarks.extend([lm.x, lm.y, lm.z])

        all_landmarks.append(landmarks)
        all_labels.append(label)
        total_processed += 1

    total_skipped += skipped
    print(f"  {class_name}: processed {len(image_files) - skipped}, skipped {skipped}")

landmarker.close()

# ── Save outputs ─────────────────────────────────────────────────────────────
X = np.array(all_landmarks, dtype=np.float32)
y = np.array(all_labels, dtype=np.int64)

np.save(os.path.join(PROJECT_ROOT, "X.npy"), X)
np.save(os.path.join(PROJECT_ROOT, "y.npy"), y)

with open(os.path.join(PROJECT_ROOT, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print(f"Total images processed : {total_processed}")
print(f"Total images skipped   : {total_skipped}")
print(f"Classes found          : {len(class_names)}")
print(f"X.npy shape            : {X.shape}")
print(f"y.npy shape            : {y.shape}")
print(f"Saved to               : {PROJECT_ROOT}")
print("=" * 50)
