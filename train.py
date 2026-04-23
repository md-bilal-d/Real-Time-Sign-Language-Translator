"""
train.py
========
Trains a PyTorch MLP on the extracted MediaPipe landmark data.

Architecture (ASLClassifier):
    63 → 256 (ReLU, Dropout 0.3) → 128 (ReLU, Dropout 0.2) → 29

Outputs:
    - model.pth        — best model checkpoint (by val accuracy)
    - scaler.pkl       — fitted StandardScaler
    - training_curve.png — loss & accuracy plot
"""

import os
import json
import numpy as np
import joblib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = (
    r"C:\Users\SPODY\OneDrive\Desktop\projects"
    r"\Real-Time Sign Language Translator"
)

# ── Load data ────────────────────────────────────────────────────────────────
X = np.load(os.path.join(PROJECT_ROOT, "X.npy"))
y = np.load(os.path.join(PROJECT_ROOT, "y.npy"))

with open(os.path.join(PROJECT_ROOT, "label_map.json"), "r") as f:
    label_map = json.load(f)

# ── Filter out classes with too few samples ──────────────────────────────────
counts = np.bincount(y)
min_samples = 5
valid_classes = np.where(counts >= min_samples)[0]

if len(valid_classes) < len(counts):
    print(f"Filtering out classes with < {min_samples} samples...")
    # Find which classes are dropped
    dropped = set(range(len(counts))) - set(valid_classes)
    for c in dropped:
        if str(c) in label_map:
            print(f"  Dropped class '{label_map[str(c)]}' ({counts[c]} samples)")
    
    # Keep only valid samples
    mask = np.isin(y, valid_classes)
    X = X[mask]
    y = y[mask]
    
    # Remap labels to be contiguous 0, 1, 2...
    new_label_map = {}
    new_y = np.zeros_like(y)
    for new_idx, old_idx in enumerate(valid_classes):
        new_label_map[str(new_idx)] = label_map[str(old_idx)]
        new_y[y == old_idx] = new_idx
    y = new_y
    label_map = new_label_map
    
    # Save the updated label map so evaluate.py and app.py use it
    with open(os.path.join(PROJECT_ROOT, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

num_classes = len(label_map)
print(f"Loaded X: {X.shape}, y: {y.shape}, classes: {num_classes}")

# ── Normalize ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, os.path.join(PROJECT_ROOT, "scaler.pkl"))
print("Scaler saved to scaler.pkl")

# ── Train / Val split ────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}")

# ── PyTorch datasets ────────────────────────────────────────────────────────
train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long),
)
val_ds = TensorDataset(
    torch.tensor(X_val, dtype=torch.float32),
    torch.tensor(y_val, dtype=torch.long),
)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)


# ── Model ────────────────────────────────────────────────────────────────────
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ASLClassifier(num_classes).to(device)
print(f"Training on: {device}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ── Training loop ────────────────────────────────────────────────────────────
best_val_acc = 0.0
history = {"train_loss": [], "val_acc": []}

for epoch in range(1, 51):
    # — Train —
    model.train()
    running_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
    epoch_loss = running_loss / len(train_ds)

    # — Validate —
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    val_acc = correct / total

    history["train_loss"].append(epoch_loss)
    history["val_acc"].append(val_acc)

    print(f"Epoch {epoch:02d}/50  |  Loss: {epoch_loss:.4f}  |  Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(PROJECT_ROOT, "model.pth"))

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print("Model saved to model.pth")

# ── Training curve ───────────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(10, 5))

color_loss = "#e74c3c"
color_acc = "#2ecc71"

ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss", color=color_loss)
ax1.plot(history["train_loss"], color=color_loss, linewidth=2, label="Train Loss")
ax1.tick_params(axis="y", labelcolor=color_loss)

ax2 = ax1.twinx()
ax2.set_ylabel("Val Accuracy", color=color_acc)
ax2.plot(history["val_acc"], color=color_acc, linewidth=2, label="Val Accuracy")
ax2.tick_params(axis="y", labelcolor=color_acc)

fig.suptitle("Training Curve", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "training_curve.png"), dpi=150)
plt.close()
print("Training curve saved to training_curve.png")

# ── Classification report (on validation set) ───────────────────────────────
model.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "model.pth"), weights_only=True))
model.eval()

all_preds = []
all_true = []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(device)
        preds = model(xb).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(yb.numpy())

target_names = [label_map[str(i)] for i in range(num_classes)]
print("\n" + classification_report(all_true, all_preds, target_names=target_names))
