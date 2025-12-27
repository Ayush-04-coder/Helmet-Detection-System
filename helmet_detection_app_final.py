# =====================================================
# 🪖 Helmet Detection App (YOLOv11 + Streamlit)
# Professional Design + Image & Video Detection
# =====================================================

import streamlit as st
from ultralytics import YOLO
import tempfile
import os
import cv2
import time
from pathlib import Path
from PIL import Image

# =====================================================
# CONFIGURATION
# =====================================================
MODEL_PATH = r"D:\python\runs\detect\helmet_detector_cpu7\weights\best.pt"
OUTPUT_DIR = r"D:\python\DL2\predictions"
DEVICE = "cpu"

# =====================================================
# PAGE SETUP & STYLING
# =====================================================
st.set_page_config(page_title="Helmet Detection System", page_icon="🪖", layout="wide")

# Inject custom CSS for better look
st.markdown("""
    <style>
        body {
            background-color: #0e1117;
            color: #ffffff;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 1rem;
        }
        .stButton>button {
            background-color: #2b6cb0;
            color: white;
            font-weight: bold;
            border-radius: 10px;
            padding: 0.6rem 1.2rem;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #1a4f8a;
            transform: scale(1.05);
        }
        .css-1q8dd3e, .stMarkdown {
            font-size: 1.05rem;
        }
        h1, h2, h3 {
            color: #00c0f0 !important;
        }
        .stFileUploader {
            background-color: #1e1e1e;
            padding: 1rem;
            border-radius: 10px;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.title("🪖 Helmet Detection System")
st.markdown("""
### 🎥 Real-time Detection using YOLOv11
Upload an **image** or **video** and the system will detect if the rider is wearing a helmet or not.
""")

st.markdown("---")

# =====================================================
# LOAD YOLO MODEL (cached)
# =====================================================
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# =====================================================
# VIDEO CONVERSION UTILITY
# =====================================================
def convert_to_mp4(input_path):
    output_path = os.path.splitext(input_path)[0] + "_web.mp4"
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        st.error("⚠️ Could not open YOLO output video for conversion.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)

    cap.release()
    out.release()
    return output_path if os.path.exists(output_path) else None

# =====================================================
# SESSION STATE
# =====================================================
if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "last_output" not in st.session_state:
    st.session_state.last_output = None

# =====================================================
# SIDEBAR OPTIONS
# =====================================================
with st.sidebar:
    st.header("⚙️ Configuration")
    conf_value = st.slider("Detection Confidence", 0.3, 0.9, 0.6, 0.05)
    st.info("🎯 Tip: Higher confidence → more accurate, fewer detections.")

    if st.session_state.last_image:
        if st.button("🗑️ Remove Last Image"):
            st.session_state.last_image = None
            st.session_state.last_output = None
            st.success("Previous result cleared!")

# =====================================================
# FILE UPLOAD AREA
# =====================================================
st.subheader("📤 Upload Media File")
uploaded_file = st.file_uploader(
    "Choose an Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"]
)

# =====================================================
# PROCESS UPLOADED FILE
# =====================================================
if uploaded_file:
    file_type = uploaded_file.type
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, uploaded_file.name)

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # IMAGE DETECTION
    if "image" in file_type:
        run_name = f"run_{int(time.time())}"
        st.image(temp_path, caption="🖼 Uploaded Image", use_column_width=True)

        with st.spinner("🔍 Detecting helmets..."):
            model.predict(
                source=temp_path,
                conf=conf_value,
                save=True,
                project=OUTPUT_DIR,
                name=run_name,
                device=DEVICE
            )

        output_folder = os.path.join(OUTPUT_DIR, run_name)
        output_image = None
        for ext in [".jpg", ".png", ".jpeg"]:
            test_path = os.path.join(output_folder, Path(temp_path).stem + ext)
            if os.path.exists(test_path):
                output_image = test_path
                break

        if output_image:
            st.success("✅ Detection Complete!")
            col1, col2 = st.columns(2)
            with col1:
                st.image(temp_path, caption="Original Image", use_column_width=True)
            with col2:
                st.image(output_image, caption="Detection Result", use_column_width=True)

            st.session_state.last_image = temp_path
            st.session_state.last_output = output_image
        else:
            st.error("⚠️ No detection output image found!")

    # VIDEO DETECTION
    elif "video" in file_type:
        st.video(temp_path)
        run_name = f"video_run_{int(time.time())}"

        if st.button("▶ Run Detection on Video"):
            with st.spinner("🎥 Processing video... please wait..."):
                model.predict(
                    source=temp_path,
                    conf=conf_value,
                    save=True,
                    project=OUTPUT_DIR,
                    name=run_name,
                    device=DEVICE
                )

            output_folder = os.path.join(OUTPUT_DIR, run_name)
            output_video = None
            for f in os.listdir(output_folder):
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    output_video = os.path.join(output_folder, f)
                    break

            if output_video:
                converted_path = convert_to_mp4(output_video)
                if converted_path:
                    st.success("✅ Video Processed Successfully!")
                    st.video(converted_path)
                else:
                    st.error("⚠️ Video conversion failed.")
            else:
                st.error("❌ No output video found after YOLO processing!")

# =====================================================
# SHOW PREVIOUS DETECTION RESULT
# =====================================================
if st.session_state.last_image and st.session_state.last_output:
    st.markdown("---")
    st.subheader("🕒 Previous Detection")
    col1, col2 = st.columns(2)
    with col1:
        st.image(st.session_state.last_image, caption="🖼 Original Image", use_column_width=True)
    with col2:
        st.image(st.session_state.last_output, caption="🎯 Detection Result", use_column_width=True)
