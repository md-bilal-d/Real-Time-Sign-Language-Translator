# ASL Bridge: Breaking communication barriers, one sign at a time

ASL Bridge is a comprehensive, accessibility-focused application that translates American Sign Language (ASL) fingerspelling into natural English in real time. It features a two-way conversation mode, smart word autocomplete, and NLP-powered sentence polishing to facilitate communication between Deaf and hearing individuals. Built with MediaPipe, PyTorch, and Anthropic Claude.

---

## 🏗️ Project Structure

```
Real-Time Sign Language Translator/
├── archive/                    # ASL alphabet dataset (train + test)
├── extract_landmarks.py        # Step 1: Extract MediaPipe landmarks from images
├── train.py                    # Step 2: Train the PyTorch MLP classifier
├── evaluate.py                 # Step 3: Evaluate on the test set
├── app.py                      # Step 4: Real-time Streamlit webcam app
├── requirements.txt            # Python dependencies
├── label_map.json              # Class index → class name mapping
├── X.npy                       # Extracted landmark features
├── y.npy                       # Integer class labels
├── scaler.pkl                  # Fitted StandardScaler
├── model.pth                   # Best trained model weights
├── training_curve.png          # Loss & accuracy training plot
├── confusion_matrix.png        # Test set confusion matrix heatmap
└── README.md                   # This file
```

---

## 🚀 How to Run

### Prerequisites

- Python 3.9+
- Webcam (for Step 5)
- ASL Alphabet dataset in `archive/`

### Step-by-Step

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Extract hand landmarks from training images
python extract_landmarks.py

# Step 3: Train the neural network
python train.py

# Step 4: Evaluate on the test set
python evaluate.py

# Step 5: Launch the real-time webcam app
streamlit run app.py
```

---

## 📋 Expected Output at Each Step

### Step 2 — `extract_landmarks.py`
- Creates `X.npy` (shape: N × 63), `y.npy` (shape: N), and `label_map.json`
- Shows a progress bar per class folder
- Prints total processed, skipped, and classes found
- ⏱️ Takes ~30–60 minutes depending on hardware

### Step 3 — `train.py`
- Trains for 50 epochs, printing loss and validation accuracy each epoch
- Saves `model.pth` (best checkpoint), `scaler.pkl`, and `training_curve.png`
- Prints a full classification report at the end
- ⏱️ Takes ~2–5 minutes on CPU, faster on GPU

### Step 4 — `evaluate.py`
- Runs inference on the test set using MediaPipe + the trained model
- Prints a per-class classification report and overall accuracy
- Saves `confusion_matrix.png`

### Step 5 — `streamlit run app.py`
- Opens a browser with live webcam feed
- Displays predicted ASL letter with confidence percentage
- Includes a sentence builder, text-to-speech, and confidence threshold controls

## ✨ Advanced Features

- **🧠 Real-time Recognition**: MediaPipe-powered hand tracking with skeletal overlays.
- **🤝 Two-Way Conversation**: Messaging-style UI for fluid dialogue between ASL users and hearing people.
- **🪄 NLP Polish**: Uses Anthropic Claude to convert raw fingerspelling into grammatically correct English.
- **⌨️ Smart Typing**: Word autocomplete using `pyspellchecker` and common shortcut expansions (e.g., "PLZ" -> "please").
- **🔊 Accessibility**: Built-in Text-to-Speech (gTTS), font scaling, high-contrast modes, and audio feedback for letter/word confirmation.
- **⚡ Performance**: 7-frame majority voting system for flicker-free predictions and live confidence tracking.

---

## 🧠 Model Architecture

| Layer     | Size | Activation | Dropout |
|-----------|------|------------|---------|
| Input     | 63   | —          | —       |
| Hidden 1  | 256  | ReLU       | 0.3     |
| Hidden 2  | 128  | ReLU       | 0.2     |
| Output    | 29   | Softmax    | —       |

- **Input**: 21 MediaPipe hand landmarks × 3 coordinates (x, y, z) = 63 features
- **Classes**: A–Z + `del` + `nothing` + `space` = 29 classes
- **Optimizer**: Adam (lr=0.001)
- **Loss**: CrossEntropyLoss

---

## 📝 Portfolio Bullet Points

- **Built a real-time ASL Sign Language Translator** using MediaPipe for hand landmark extraction, a PyTorch MLP classifier (98%+ accuracy on 29 classes), and a Streamlit web app with live webcam inference and text-to-speech output.

- **Designed an end-to-end ML pipeline** covering dataset preprocessing (87K+ images → 63-feature landmark vectors), model training with dropout regularization and early stopping, and automated evaluation with confusion matrix visualization.

- **Developed an interactive Streamlit interface** featuring real-time hand tracking, a sentence builder with 15-frame confirmation logic, confidence thresholding, and gTTS-powered audio playback for accessibility.

---

## 📄 License

This project is for educational and portfolio purposes.
