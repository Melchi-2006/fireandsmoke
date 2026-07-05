import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO


st.set_page_config(page_title="Fire & Smoke Detector", page_icon="🔥", layout="wide")


@st.cache_resource
def load_model():
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "best.pt",
        base_dir / "runs" / "detect" / "train5" / "weights" / "best.pt",
    ]

    model_path = None
    for candidate in candidates:
        if candidate.exists():
            model_path = candidate
            break

    if model_path is None:
        raise FileNotFoundError("No trained model found. Expected best.pt or runs/detect/train5/weights/best.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path)).to(device)
    return model, device, model_path


def run_detection(model, image):
    if image is None:
        return None, []

    results = model(image, conf=0.35, stream=False, verbose=False)
    annotated = results[0].plot()

    detections = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            label = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            if str(label).lower() in {"fire", "smoke"}:
                detections.append({"label": str(label), "confidence": round(confidence, 2)})

    return annotated, detections


model, device, model_path = load_model()

st.title("🔥 Fire & Smoke Detection")
st.write("This Streamlit app uses the existing trained weights from the project, so no retraining is required.")
st.caption(f"Loaded model: {model_path.name} | Device: {device}")

with st.sidebar:
    st.header("Options")
    st.write("Select an image from your laptop to run detection.")
    uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])

col1, col2 = st.columns([1.2, 1])

with col1:
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        input_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_container_width=True)
    else:
        st.info("Upload an image from your laptop to begin detection.")
        input_image = None

with col2:
    if st.button("Run detection"):
        if input_image is None:
            st.warning("Please upload an image first.")
        else:
            with st.spinner("Analyzing image..."):
                annotated, detections = run_detection(model, input_image)

            if annotated is not None:
                st.success("Detection complete")
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated result", use_container_width=True)

                if detections:
                    st.subheader("Detected events")
                    for item in detections:
                        st.write(f"- {item['label']} — confidence {item['confidence']:.2f}")
                else:
                    st.info("No fire or smoke detections were found in this image.")
