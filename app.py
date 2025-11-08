import streamlit as st
import numpy as np
import cv2
import tempfile
import os
import torch
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ====== SETTINGS ======
IMG_SIZE = (64, 64)
MAX_FRAMES = 40
SEQ_LEN = 20
FEATURE_DIM = 1280

CLASS_NAMES = [
    "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam",
    "BandMarching", "BaseballPitch", "BasketballShooting", "BasketballDunk",
    "BenchPress", "Biking", "BilliardsShot", "BlowDryHair", "BlowingCandles",
    "BodyWeightSquats", "Bowling", "BoxingPunchingBag", "BoxingSpeedBag",
    "Breaststroke", "BrushingTeeth", "CleanAndJerk", "CliffDiving",
    "CricketBowling", "CricketShot", "CuttingInKitchen", "Diving", "Drumming",
    "Fencing", "FieldHockeyPenalty", "FloorGymnastics", "FrisbeeCatch",
    "FrontCrawl", "GolfSwing", "Haircut", "HammerThrow", "Hammering",
    "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump", "HorseRace",
    "HorseRiding", "HulaHoop", "IceDancing", "JavelinThrow", "JugglingBalls",
    "JumpRope", "JumpingJack", "Kayaking", "Knitting", "LongJump", "Lunges",
    "MilitaryParade", "MixingBatter", "MoppingFloor", "Nunchucks", "ParallelBars",
    "PizzaTossing", "PlayingGuitar", "PlayingPiano", "PlayingTabla", "PlayingViolin",
    "PlayingCello", "PlayingDaf", "PlayingDhol", "PlayingFlute", "PlayingSitar",
    "PoleVault", "PommelHorse", "PullUps", "Punch", "PushUps", "Rafting",
    "RockClimbingIndoor", "RopeClimbing", "Rowing", "SalsaSpins", "ShavingBeard",
    "Shotput", "SkateBoarding", "Skiing", "Skijet", "SkyDiving", "SoccerJuggling",
    "SoccerPenalty", "StillRings", "SumoWrestling", "Surfing", "Swing",
    "TableTennisShot", "TaiChi", "TennisSwing", "ThrowDiscus", "TrampolineJumping",
    "Typing", "UnevenBars", "VolleyballSpiking", "WalkingWithADog",
    "WallPushups", "WritingOnBoard", "YoYo"
]

st.title("🎥 Human Action Recognition Demo")
st.sidebar.header("Select Model")
model_type = st.sidebar.selectbox("Choose Model", ["3D CNN (PyTorch)", "CNN + LSTM (TensorFlow)"])

# ====== LOAD MODELS ======

@st.cache_resource
def load_pytorch_model():
    model = torch.load("3dcnn.pth", map_location=torch.device("cpu"), weights_only=False)
    model.eval()
    return model

@st.cache_resource
def load_tf_model():
    return load_model("convolstm.h5")

# MobileNet feature extractor
mobilenet = MobileNetV2(input_shape=(224,224,3), include_top=False, pooling="avg")

# Choose model
if model_type.startswith("3D"):
    model = load_pytorch_model()
    framework = "pytorch"
else:
    model = load_tf_model()
    framework = "tensorflow"


# ====== VIDEO PROCESSING ======

def load_video(path):
    cap = cv2.VideoCapture(path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, IMG_SIZE)
        frames.append(frame)
        if len(frames) == MAX_FRAMES:
            break

    cap.release()
    frames = np.array(frames, dtype=np.float32) / 255.0

    if len(frames) < MAX_FRAMES:
        pad = MAX_FRAMES - len(frames)
        frames = np.concatenate([frames, np.zeros((pad, *IMG_SIZE, 3))])

    return frames


# Extract MobileNet features → (1,SEQ_LEN,FEATURE_DIM)
def extract_mobilenet_features(frames):
    feats = []
    for frame in frames:
        img = cv2.resize(frame, (224, 224))
        img = preprocess_input(img)
        embed = mobilenet.predict(np.expand_dims(img, axis=0), verbose=0)
        feats.append(embed[0])    # 1280 dims

    feats = np.array(feats)

    # Pad/truncate to SEQ_LEN
    if len(feats) >= SEQ_LEN:
        feats = feats[:SEQ_LEN]
    else:
        pad = SEQ_LEN - len(feats)
        feats = np.vstack([feats, np.zeros((pad, FEATURE_DIM))])

    return np.expand_dims(feats, axis=0)


# ====== FILE UPLOAD ======

uploaded_file = st.file_uploader("Upload a video", type=["mp4","avi","mov"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tfile:
        tfile.write(uploaded_file.read())

    frames = load_video(tfile.name)
    st.success("✅ Video Loaded Successfully!")

    # ====== PREDICT ======
    if framework == "tensorflow":
        X = extract_mobilenet_features(frames)   # ✅ (1,20,1280)
        preds = model.predict(X)
        pred_class = np.argmax(preds)

    else:   # PyTorch
        X = torch.from_numpy(frames).unsqueeze(0).permute(0, 4, 1, 2, 3)

        with torch.no_grad():
            preds = model(X)
        pred_class = torch.argmax(preds, dim=1).item()

    action_name = CLASS_NAMES[pred_class]
    st.success(f"✅ Predicted Action: {action_name}")

    os.remove(tfile.name)