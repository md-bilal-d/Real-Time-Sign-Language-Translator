"""
app.py — ASL Bridge
===================
Breaking communication barriers, one sign at a time.

A comprehensive accessibility tool for two-way communication between
Deaf and hearing individuals. 

Features:
- Real-time ASL fingerspelling recognition (MediaPipe + PyTorch)
- Prediction Smoothing (7-frame majority vote)
- Smart Word Autocomplete (pyspellchecker)
- NLP Sentence Polishing (Anthropic Claude API)
- Text Shortcuts & Auto-expansion
- Two-Way Conversation Mode (Messaging UI)
- Accessibility: High Contrast, Font Scaling, Dark/Light Mode
- Audio Feedback: Dings and Success tones
- Session Statistics & Confidence Tracking
"""

import os
import json
import io
import time
import cv2
import numpy as np
import joblib
import torch
import torch.nn as nn
import streamlit as st
from gtts import gTTS
from collections import deque, Counter
from spellchecker import SpellChecker
from scipy.io import wavfile
import anthropic
import datetime

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK_PATH = os.path.join(PROJECT_ROOT, "hand_landmarker.task")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "label_map.json")
SCALER_PATH = os.path.join(PROJECT_ROOT, "scaler.pkl")
MODEL_PTH_PATH = os.path.join(PROJECT_ROOT, "model.pth")

# ── MediaPipe & Tasks ────────────────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Model Definition ────────────────────────────────────────────────────────
class ASLClassifier(nn.Module):
    def __init__(self, num_classes=28):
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

# ── Audio Generation ────────────────────────────────────────────────────────
def generate_beep(frequency, duration, volume=0.5, sample_rate=44100):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(frequency * t * 2 * np.pi)
    audio = (tone * volume * 32767).astype(np.int16)
    byte_io = io.BytesIO()
    wavfile.write(byte_io, sample_rate, audio)
    return byte_io.getvalue()

DING_SOUND = generate_beep(880, 0.1)     # High pitch for letter
SUCCESS_SOUND = generate_beep(440, 0.3)  # Lower pitch for word

# ── Cached Loading ──────────────────────────────────────────────────────────
@st.cache_resource
def load_resources():
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    scaler = joblib.load(SCALER_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ASLClassifier(num_classes).to(device)
    model.load_state_dict(torch.load(MODEL_PTH_PATH, map_location=device, weights_only=True))
    model.eval()
    
    base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    
    spell = SpellChecker()
    
    return model, scaler, label_map, device, landmarker, spell

# ── Constants & Config ───────────────────────────────────────────────────────
ASL_SHORTCUTS = {
    "U": "you", "R": "are", "UR": "you are", "PLZ": "please",
    "TNX": "thank you", "TY": "thank you", "GM": "good morning",
    "GN": "good night", "HRU": "how are you", "ILY": "I love you",
    "WYD": "what are you doing", "NVM": "never mind", "BRB": "be right back"
}

st.set_page_config(page_title="ASL Bridge", page_icon="🤟", layout="wide")

# ── Custom CSS for Accessibility & Chat ─────────────────────────────────────
def apply_custom_styles(high_contrast, font_size, dark_mode):
    bg_color = "#000000" if high_contrast else ("#1e1e1e" if dark_mode else "#f0f2f6")
    text_color = "#ffffff" if high_contrast or dark_mode else "#000000"
    
    st.markdown(f"""
    <style>
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    .chat-bubble {{
        padding: 15px;
        border-radius: 20px;
        margin-bottom: 10px;
        max-width: 80%;
        font-size: {font_size}px;
    }}
    .chat-left {{
        background-color: #2c3e50;
        color: white;
        align-self: flex-start;
        margin-right: auto;
    }}
    .chat-right {{
        background-color: #ecf0f1;
        color: black;
        align-self: flex-end;
        margin-left: auto;
        text-align: right;
    }}
    .shortcut-expanded {{
        color: #2ecc71;
        font-weight: bold;
    }}
    </style>
    """, unsafe_allow_html=True)

# ── Main Logic ──────────────────────────────────────────────────────────────
model, scaler, label_map, device, landmarker, spell = load_resources()

# Initialize session state
if "sentence" not in st.session_state: st.session_state.sentence = ""
if "current_word" not in st.session_state: st.session_state.current_word = ""
if "last_letter" not in st.session_state: st.session_state.last_letter = ""
if "letter_count" not in st.session_state: st.session_state.letter_count = 0
if "prev_timestamp" not in st.session_state: st.session_state.prev_timestamp = 0
if "smoothing_buffer" not in st.session_state: st.session_state.smoothing_buffer = deque(maxlen=7)
if "confidence_history" not in st.session_state: st.session_state.confidence_history = deque([0]*30, maxlen=30)
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "stats" not in st.session_state:
    st.session_state.stats = {"letters": 0, "words": 0, "sentences": 0, "start_time": time.time()}
if "polished_sentence" not in st.session_state: st.session_state.polished_sentence = ""

# Sidebar Features
with st.sidebar:
    st.title("🤟 ASL Bridge")
    st.caption("Breaking communication barriers")
    
    # Accessibility
    st.subheader("🕶️ Accessibility")
    high_contrast = st.toggle("High Contrast Mode")
    dark_mode = st.toggle("Dark Mode Right Panel", value=True)
    font_size = st.slider("Display Font Size", 16, 48, 28)
    apply_custom_styles(high_contrast, font_size, dark_mode)
    
    # Mode Toggle
    conv_mode = st.toggle("💬 Conversation Mode", value=False)
    
    # Quick Phrases
    st.subheader("⚡ Quick Phrases")
    phrases = ["Hello", "Thank you", "Please", "Yes", "No", "Help me", "I understand", "Repeat please", "Good morning", "How are you", "Nice to meet you", "I am deaf", "Can you write it?", "Slow down please"]
    for p in phrases:
        if st.button(p, use_container_width=True):
            st.session_state.sentence += f" {p}"
            st.session_state.stats["words"] += 1
            st.rerun()

    # Number Pad
    st.subheader("🔢 Number Pad")
    cols = st.columns(3)
    for i in range(1, 10):
        if cols[(i-1)%3].button(str(i), use_container_width=True):
            st.session_state.sentence += str(i)
            st.rerun()
    if st.columns(3)[1].button("0", use_container_width=True):
        st.session_state.sentence += "0"
        st.rerun()

    # Statistics
    st.subheader("📊 Session Stats")
    duration = int(time.time() - st.session_state.stats["start_time"])
    st.metric("Time", f"{duration//60}:{duration%60:02d}")
    st.metric("Letters Signed", st.session_state.stats["letters"])
    st.metric("Words Completed", st.session_state.stats["words"])
    avg_conf = sum(st.session_state.confidence_history)/max(1, len(st.session_state.confidence_history))
    st.metric("Avg Confidence", f"{avg_conf*100:.1f}%")

    run_webcam = st.checkbox("▶️ Start Webcam", value=False)

# Header & Status
st.title("🤟 ASL Bridge")
status_placeholder = st.empty()

col_left, col_right = st.columns([3, 2])

with col_left:
    frame_placeholder = st.empty()
    conf_chart_placeholder = st.empty()

with col_right:
    st.subheader("⌨️ Text Interface")
    
    # Word Autocomplete
    st.write("Suggestions:")
    sug_cols = st.columns(3)
    if st.session_state.current_word:
        candidates = list(spell.candidates(st.session_state.current_word) or [])[:3]
        for i, cand in enumerate(candidates):
            if sug_cols[i].button(cand, key=f"sug_{i}"):
                st.session_state.sentence = st.session_state.sentence[: -len(st.session_state.current_word)] + cand + " "
                st.session_state.current_word = ""
                st.session_state.stats["words"] += 1
                st.rerun()
    
    # Display Sentence
    st.markdown(f'<div style="font-size: {font_size}px; border: 1px solid #ccc; padding: 10px; border-radius: 5px;">{st.session_state.sentence}<span style="color: #3498db; border-bottom: 2px solid #3498db;">{st.session_state.current_word}</span></div>', unsafe_allow_html=True)
    
    # Control Buttons
    btn_cols = st.columns([1, 1, 1])
    if btn_cols[0].button("🗑️ Clear", use_container_width=True):
        st.session_state.sentence = ""; st.session_state.current_word = ""; st.rerun()
    
    if btn_cols[1].button("✨ Polish", use_container_width=True):
        if "ANTHROPIC_API_KEY" in st.secrets:
            client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
            try:
                response = client.messages.create(
                    model="claude-3-5-sonnet-20241022",
                    max_tokens=1000,
                    system="You are an ASL interpreter assistant. Convert the fingerspelled text into a natural English sentence. Return ONLY the sentence.",
                    messages=[{"role": "user", "content": st.session_state.sentence + st.session_state.current_word}]
                )
                st.session_state.polished_sentence = response.content[0].text
            except Exception as e:
                st.error(f"Claude Error: {e}")
        else:
            st.warning("Set ANTHROPIC_API_KEY in .streamlit/secrets.toml")

    if btn_cols[2].button("🔊 Speak", use_container_width=True):
        text_to_speak = st.session_state.polished_sentence or (st.session_state.sentence + st.session_state.current_word)
        if text_to_speak.strip():
            tts = gTTS(text=text_to_speak, lang="en")
            fp = io.BytesIO(); tts.write_to_fp(fp); fp.seek(0)
            st.audio(fp, format="audio/mp3", autoplay=True)
            st.session_state.stats["sentences"] += 1

    if st.session_state.polished_sentence:
        st.success(f"**Interpreted:** {st.session_state.polished_sentence}")

    # Conversation Mode UI
    if conv_mode:
        st.markdown("---")
        st.subheader("💬 Conversation History")
        chat_container = st.container(height=300)
        for msg in st.session_state.chat_history:
            alignment = "chat-left" if msg["sender"] == "ASL User" else "chat-right"
            chat_container.markdown(f'<div class="chat-bubble {alignment}"><b>{msg["sender"]}</b>: {msg["text"]}<br><small>{msg["time"]}</small></div>', unsafe_allow_html=True)
        
        # Hearing person input
        reply = st.text_input("Type your reply (Hearing Person)", key="hearing_reply")
        if reply:
            now = datetime.datetime.now().strftime("%H:%M")
            st.session_state.chat_history.append({"sender": "Hearing Person", "text": reply, "time": now})
            # Large display for deaf person
            st.markdown(f'<div style="font-size: 40px; color: #e67e22; font-weight: bold; background: #fff3e0; padding: 20px; border-radius: 10px; margin-top: 20px;">{reply}</div>', unsafe_allow_html=True)
            # Auto TTS for hearing person's reply
            tts = gTTS(text=reply, lang="en")
            fp = io.BytesIO(); tts.write_to_fp(fp); fp.seek(0)
            st.audio(fp, format="audio/mp3", autoplay=True)
            # Clear input
            st.session_state.hearing_reply = "" # This doesn't work directly in current ST, but placeholder for logic

        if st.button("💾 Save Conversation"):
            hist_str = "\n".join([f"{m['sender']} ({m['time']}): {m['text']}" for m in st.session_state.chat_history])
            st.download_button("Download TXT", hist_str, file_name="conversation.txt")

# Drawing Helper
def draw_hand(frame, hand, w, h):
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
    for p in points: cv2.circle(frame, p, 5, (0, 255, 0), -1)
    conns = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
    for s, e in conns: cv2.line(frame, points[s], points[e], (0, 255, 0), 2)

# Webcam Loop
if run_webcam:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("No Webcam")
    else:
        while run_webcam:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            ts = int(time.time() * 1000)
            if ts <= st.session_state.prev_timestamp: ts = st.session_state.prev_timestamp + 1
            st.session_state.prev_timestamp = ts
            
            result = landmarker.detect_for_video(mp_image, ts)
            pred_letter = "—"; confidence = 0.0
            
            if result.hand_landmarks:
                status_placeholder.markdown("🟢 **Model Active**")
                hand = result.hand_landmarks[0]
                draw_hand(frame, hand, w, h)
                lms = []
                for lm in hand: lms.extend([lm.x, lm.y, lm.z])
                X = scaler.transform([lms])
                with torch.no_grad():
                    out = model(torch.tensor(X, dtype=torch.float32).to(device))
                    probs = torch.softmax(out, dim=1)
                    conf, idx = probs.max(dim=1)
                    confidence = conf.item()
                    pred_letter = label_map[str(idx.item())]
                
                if confidence < 0.7: pred_letter = "—"
            else:
                status_placeholder.markdown("🔴 **No hand detected**")
            
            # Smoothing & Logic
            st.session_state.smoothing_buffer.append(pred_letter)
            st.session_state.confidence_history.append(confidence)
            
            smooth_letter = Counter(st.session_state.smoothing_buffer).most_common(1)[0][0]
            
            if smooth_letter != "—":
                if smooth_letter == st.session_state.last_letter:
                    st.session_state.letter_count += 1
                else:
                    st.session_state.last_letter = smooth_letter
                    st.session_state.letter_count = 1
                
                if st.session_state.letter_count == 15:
                    st.audio(DING_SOUND, format="audio/wav", autoplay=True)
                    if smooth_letter == "space":
                        expanded = ASL_SHORTCUTS.get(st.session_state.current_word.upper(), st.session_state.current_word)
                        st.session_state.sentence += expanded + " "
                        st.session_state.current_word = ""
                        st.session_state.stats["words"] += 1
                        st.audio(SUCCESS_SOUND, format="audio/wav", autoplay=True)
                    elif smooth_letter == "del":
                        if st.session_state.current_word: st.session_state.current_word = st.session_state.current_word[:-1]
                        else: st.session_state.sentence = st.session_state.sentence[:-2] if st.session_state.sentence.endswith(" ") else st.session_state.sentence[:-1]
                    else:
                        st.session_state.current_word += smooth_letter
                    st.session_state.stats["letters"] += 1
                    st.session_state.letter_count = 0
            
            # UI Updates
            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            conf_chart_placeholder.line_chart(list(st.session_state.confidence_history))
            time.sleep(0.01)
        cap.release()
else:
    status_placeholder.info("Start webcam in sidebar to begin.")
