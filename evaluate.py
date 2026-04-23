"""
evaluate.py
===========
Evaluates the trained ASL classifier on the test dataset.

Uses the new MediaPipe Tasks API (HandLandmarker).

Test folder structure:
    A_test/, B_test/, … Z_test/, nothing_test/, space_test/
Each folder is stripped of the "_test" suffix to recover the class name.

Outputs:
    - Classification report (stdout)
    - Overall test accuracy (stdout)
    - confusion_matrix.png — seaborn heatmap with class names
"""

import os
import json
import numpy as np
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = (
    r"C:\Users\SPODY\OneDrive\Desktop\projects"
    r"\Real-Time Sign Language Translator"
)
TEST_DIR = (
    r"C:\Users\SPODY\OneDrive\Desktop\projects"
    r"\Real-Time Sign Language Translator"
    r"\archive\asl_alphabet_test\asl_alphabet_test"
)
MODEL_TASK_PATH = os.path.join(PROJECT_ROOT, "hand_landmarker.task")


# ── Model definition (must match train.py) ───────────────────────────────────
class ASLClassifier(nn.Module):
    def __init__(self, num_classes=29):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ── Load model, scaler, label_map ────────────────────────────────────────────
with open(os.path.join(PROJECT_ROOT, "label_map.json"), "r") as f:
    label_map = json.load(f)

num_classes = len(label_map)
name_to_label = {v: int(k) for k, v in label_map.items()}

scaler = joblib.load(os.path.join(PROJECT_ROOT, "scaler.pkl"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ASLClassifier(num_classes).to(device)
model.load_state_dict(
    torch.load(os.path.join(PROJECT_ROOT, "model.pth"), map_location=device, weights_only=True)
)
model.eval()
print(f"Model loaded on {device}")

# ── MediaPipe HandLandmarker setup ───────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ── Process test files ───────────────────────────────────────────────────────
test_files = sorted(
    [f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
)

all_true = []
all_pred = []
total_skipped = 0

for img_file in tqdm(test_files, desc="Evaluating Test Set", unit="img"):
    # Strip "_test.jpg" suffix to get the class name
    class_name = os.path.splitext(img_file)[0].replace("_test", "")

    if class_name not in name_to_label:
        print(f"Skipping unknown class file: {img_file}")
        continue

    label = name_to_label[class_name]
    img_path = os.path.join(TEST_DIR, img_file)

    try:
        mp_image = mp.Image.create_from_file(img_path)
    except Exception:
        total_skipped += 1
        continue

    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        total_skipped += 1
        continue

    hand = result.hand_landmarks[0]
    landmarks = []
    for lm in hand:
        landmarks.extend([lm.x, lm.y, lm.z])

    # Scale and predict
    X_test = scaler.transform([landmarks])
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

    with torch.no_grad():
        output = model(X_tensor)
        pred = output.argmax(dim=1).item()

    all_true.append(label)
    all_pred.append(pred)

landmarker.close()

# ── Results ──────────────────────────────────────────────────────────────────
target_names = [label_map[str(i)] for i in range(num_classes)]

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(all_true, all_pred, labels=list(range(num_classes)), target_names=target_names, zero_division=0))

test_acc = accuracy_score(all_true, all_pred)
print(f"Overall Test Accuracy: {test_acc:.4f}  ({test_acc * 100:.2f}%)")
print(f"Total test images evaluated: {len(all_true)}")
print(f"Total skipped (no hand detected): {total_skipped}")

# ── Confusion matrix ────────────────────────────────────────────────────────
cm = confusion_matrix(all_true, all_pred, labels=list(range(num_classes)))

plt.figure(figsize=(16, 14))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names,
    linewidths=0.5,
    linecolor="gray",
)
plt.xlabel("Predicted", fontsize=13)
plt.ylabel("True", fontsize=13)
plt.title("ASL Classifier — Test Set Confusion Matrix", fontsize=15, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "confusion_matrix.png"), dpi=150)
plt.close()
print("\nConfusion matrix saved to confusion_matrix.png")
