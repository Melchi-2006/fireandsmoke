from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

try:
    import av
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False


st.set_page_config(page_title="Fire & Smoke Detector", page_icon="🔥", layout="wide")

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root {
  color-scheme: dark;
}
html, body, [data-testid="stAppViewContainer"] {
  background: linear-gradient(135deg, #05070c 0%, #090d16 45%, #111621 100%);
  color: #f5efe3;
  font-family: 'Inter', sans-serif;
}
.block-container {
  padding-top: 1rem !important;
  padding-bottom: 2rem !important;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(7,10,16,0.98) 0%, rgba(17,22,33,0.98) 100%);
  border-right: 1px solid rgba(255,140,0,0.18);
  box-shadow: inset -1px 0 0 rgba(255,255,255,0.02);
}
[data-testid="stSidebar"] section {
  padding-top: 1rem;
}
.st-emotion-cache-1v0mbdj, .st-emotion-cache-1y4p8pa {
  background: transparent !important;
}
div[data-testid="stFileUploader"] > label,
div[data-testid="stCheckbox"] label,
div[data-testid="stButton"] button,
.stTextInput label,
.stSelectbox label {
  color: #ffe2b7 !important;
}
div[data-testid="stButton"] > button {
  background: linear-gradient(135deg, #ff7a00 0%, #ff4d00 100%);
  border: 1px solid rgba(255,255,255,0.15);
  color: white;
  border-radius: 999px;
  box-shadow: 0 10px 30px rgba(255, 90, 0, 0.24);
  transition: transform 180ms ease, box-shadow 180ms ease;
}
div[data-testid="stButton"] > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 34px rgba(255, 90, 0, 0.3);
}
.stSlider > div > div > div {
  background: linear-gradient(90deg, #ff7a00, #ff4d00) !important;
}
div[data-testid="stMetric"] {
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 20px;
  padding: 1rem 1rem 0.8rem;
  box-shadow: 0 12px 30px rgba(0,0,0,0.18);
}
div[data-testid="stAlert"], .status-card, .glass-card {
  border-radius: 20px;
  border: 1px solid rgba(255,140,0,0.16);
  background: rgba(10, 14, 22, 0.86);
  box-shadow: 0 16px 46px rgba(0,0,0,0.22);
  backdrop-filter: blur(18px);
}
.kpi-card {
  background: linear-gradient(145deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 20px;
  padding: 1rem 1.1rem;
  box-shadow: 0 16px 45px rgba(0,0,0,0.2);
  transition: transform 180ms ease, border-color 180ms ease;
}
.kpi-card:hover {
  transform: translateY(-2px);
  border-color: rgba(255,140,0,0.3);
}
.feed-shell {
  background: linear-gradient(145deg, rgba(10, 14, 22, 0.96), rgba(8, 10, 16, 0.96));
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 24px;
  padding: 1rem;
  box-shadow: 0 18px 60px rgba(0,0,0,0.28);
}
.table-shell {
  overflow: hidden;
  border-radius: 18px;
  border: 1px solid rgba(255,255,255,0.06);
  background: rgba(4,7,11,0.9);
}
.table-shell table { width: 100%; border-collapse: collapse; }
.table-shell th, .table-shell td {
  padding: 0.78rem 0.95rem;
  text-align: left;
  border-bottom: 1px solid rgba(255,255,255,0.06);
}
.table-shell tr:nth-child(even) { background: rgba(255,255,255,0.03); }
.badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0.24rem 0.6rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.badge.fire { background: rgba(255,60,60,0.16); color: #ff9d9d; border: 1px solid rgba(255,60,60,0.24); }
.badge.smoke { background: rgba(101,136,255,0.16); color: #a9c4ff; border: 1px solid rgba(101,136,255,0.24); }
.alert-banner {
  animation: pulse 1.4s infinite;
  border-radius: 20px;
  padding: 1rem 1.1rem;
  margin-bottom: 1rem;
  background: linear-gradient(90deg, rgba(255,80,0,0.2), rgba(255,90,0,0.1));
  border: 1px solid rgba(255,140,0,0.24);
  color: #ffe4b8;
  box-shadow: 0 18px 45px rgba(255,90,0,0.14);
}
@keyframes pulse {
  0%, 100% { transform: scale(1); }
  50% { transform: scale(1.01); }
}
::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #ff7a00, #ff4d00); border-radius: 999px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_header(model_name: str, device_name: str):
    now = datetime.now().strftime("%A, %b %d %Y • %H:%M:%S")
    status_label = "Model ready" if model_name else "Idle"
    status_class = "ready" if model_name else "idle"
    st.markdown(
        f"""
        <div class="glass-card" style="padding: 1.1rem 1.2rem; margin-bottom: 1rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;">
            <div>
              <div style="display:flex; align-items:center; gap:0.7rem; margin-bottom:0.35rem;">
                <div style="font-size:1.4rem;">🔥</div>
                <div>
                  <div style="font-size:1.05rem; font-weight:700;">Fire & Smoke Intelligence Console</div>
                  <div style="font-size:0.9rem; color:#8f96a8;">YOLO-powered visual hazard monitoring</div>
                </div>
              </div>
            </div>
            <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap;">
              <div style="display:flex; align-items:center; gap:0.45rem; padding:0.4rem 0.75rem; border-radius:999px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.06);">
                <span style="width:10px; height:10px; border-radius:50%; background:{'linear-gradient(135deg, #30e07d, #20b463)' if status_class == 'ready' else '#ff5a5a'}; display:inline-block; box-shadow:0 0 12px {'rgba(48,224,125,0.5)' if status_class == 'ready' else 'rgba(255,90,90,0.35)'};"></span>
                <span style="font-size:0.92rem; color:#f3e9d4;">{status_label}</span>
              </div>
              <div style="font-size:0.92rem; color:#8f96a8;">{now}</div>
              <div style="font-size:0.92rem; color:#8f96a8;">Model: {model_name}</div>
              <div style="font-size:0.92rem; color:#8f96a8;">Runtime: {device_name}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(mode, confidence, uploaded_file, video_file, history):
    with st.sidebar:
        st.markdown("### Mission Control")
        st.caption("Choose the input source and tune the alert sensitivity.")

        mode = st.radio(
            "Analysis mode",
            ["Image Upload", "Live Webcam", "Video File"],
            index=["Image Upload", "Live Webcam", "Video File"].index(mode),
            horizontal=False,
        )
        confidence = st.slider("Confidence threshold", 0.1, 0.95, confidence, 0.05)

        st.markdown("#### Model & system")
        st.info("Loaded from local YOLO weights for fast inference.")
        st.caption("Model path: best.pt")
        st.caption("Detection classes: fire, smoke")

        if mode == "Image Upload":
            uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"], label_visibility="visible")
        elif mode == "Video File":
            video_file = st.file_uploader("Upload video", type=["mp4", "mov", "avi"], label_visibility="visible")
        else:
            st.info("Webcam streaming is ready when the browser grants access.")

        st.divider()
        st.markdown("#### Detection history")
        if history:
            for item in history[-4:][::-1]:
                st.write(f"• {item['label']} · {item['confidence']:.2f} · {item['timestamp']}")
        else:
            st.caption("No detections recorded yet.")

    return mode, confidence, uploaded_file, video_file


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


def run_detection(model, image, conf=0.35):
    if image is None:
        return None, []

    results = model(image, conf=conf, stream=False, verbose=False)
    annotated = results[0].plot()

    detections = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            label = str(model.names[int(box.cls[0])])
            confidence = float(box.conf[0])
            if str(label).lower() in {"fire", "smoke"}:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                detections.append(
                    {
                        "label": label,
                        "confidence": round(confidence, 2),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    }
                )

    return annotated, detections


if WEBRTC_AVAILABLE:
    LAST_LIVE_FRAME = None
    LAST_LIVE_DETECTIONS = []

    class VideoProcessor:
        def __init__(self, model):
            self.model = model

        def recv(self, frame):
            global LAST_LIVE_FRAME, LAST_LIVE_DETECTIONS
            img = frame.to_ndarray(format="bgr24")
            annotated, detections = run_detection(self.model, img)
            LAST_LIVE_FRAME = annotated
            LAST_LIVE_DETECTIONS = detections
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def render_metrics(detections):
    fire_count = sum(1 for item in detections if item["label"].lower() == "fire")
    smoke_count = sum(1 for item in detections if item["label"].lower() == "smoke")
    avg_confidence = round(sum(item["confidence"] for item in detections) / len(detections), 2) if detections else 0.0

    metrics = [
        ("Total detections", len(detections), "📡", "#ffb86b"),
        ("Fire count", fire_count, "🔥", "#ff4d4d"),
        ("Smoke count", smoke_count, "🌫️", "#7ec8ff"),
        ("Avg confidence", f"{avg_confidence:.2f}", "⚡", "#7df2bd"),
    ]

    cols = st.columns(4)
    for col, (title, value, icon, color) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.3rem;">
                    <div style="font-size:0.82rem; color:#8f96a8; text-transform:uppercase; letter-spacing:0.2em;">{title}</div>
                    <div style="font-size:1rem;">{icon}</div>
                  </div>
                  <div style="font-size:1.45rem; font-weight:700; color:{color};">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_alerts(detections, threshold):
    if not detections:
        st.markdown(
            """
            <div class="alert-banner" style="display:flex; justify-content:space-between; align-items:center;">
              <div><strong>No active alerts</strong><br/>The current feed is clear or the threshold is too strict.</div>
              <div>🛡️</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    high_conf = [item for item in detections if item["confidence"] >= threshold]
    if high_conf:
        top = high_conf[0]
        st.markdown(
            f"""
            <div class="alert-banner">
              <strong>⚠️ {top['label']} detected with {top['confidence']:.2f} confidence</strong><br/>
              Immediate review recommended for hazard assessment.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.toast(f"{top['label']} detected at {top['confidence']:.2f} confidence")
    else:
        st.info("Detections are present but below the current alert threshold.")


def render_detection_feed(annotated_image, detections, mode):
    st.markdown("### Detection workspace")
    with st.container():
        st.markdown(
            f"""
            <div class="feed-shell">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.6rem; margin-bottom:0.8rem;">
                <div style="font-size:1rem; font-weight:700;">{mode} feed</div>
                <div style="font-size:0.9rem; color:#8f96a8;">Live detection canvas · Bounding boxes rendered in-session</div>
              </div>
            """,
            unsafe_allow_html=True,
        )
        if annotated_image is not None:
            st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_column_width="always")
        else:
            st.markdown(
                """
                <div style="min-height: 360px; border: 1px dashed rgba(255,255,255,0.12); border-radius: 20px; display:flex; align-items:center; justify-content:center; color:#8f96a8; background:rgba(255,255,255,0.02);">
                  Upload an image or enable webcam access to begin detection.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def render_detection_table(detections):
    if not detections:
        st.caption("No fire or smoke detections have been recorded for the current input.")
        return

    rows = []
    for item in detections:
        label = item["label"].lower()
        badge_class = "fire" if label == "fire" else "smoke"
        rows.append(
            f"<tr><td><span class='badge {badge_class}'>{item['label']}</span></td><td>{item['confidence']:.2f}</td><td>{item['bbox'][0]:.0f}, {item['bbox'][1]:.0f}</td><td>{item['bbox'][2]:.0f}, {item['bbox'][3]:.0f}</td></tr>"
        )

    st.markdown(
        """
        <div style="margin-top: 1rem;">
          <div style="font-size:0.95rem; font-weight:700; margin-bottom:0.6rem;">Detection log</div>
          <div class="table-shell">
            <table>
              <thead>
                <tr>
                  <th>Label</th>
                  <th>Confidence</th>
                  <th>Top-left</th>
                  <th>Bottom-right</th>
                </tr>
              </thead>
              <tbody>
        """
        + "".join(rows)
        + """
              </tbody>
            </table>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        """
        <div style="margin-top: 1.4rem; text-align:center; color:#7a8292; font-size:0.85rem;">
          Fire & Smoke Detector · Command Center UI · Built for polished monitoring workflows
        </div>
        """,
        unsafe_allow_html=True,
    )


model, device, model_path = load_model()

st.session_state.setdefault("history", [])
st.session_state.setdefault("mode", "Image Upload")
st.session_state.setdefault("confidence", 0.35)

render_header(model_path.name, device)

mode, confidence, uploaded_file, video_file = render_sidebar(
    st.session_state["mode"],
    st.session_state["confidence"],
    None,
    None,
    st.session_state["history"],
)
st.session_state["mode"] = mode
st.session_state["confidence"] = confidence

input_image = None
annotated = None
detections = []

if mode == "Image Upload" and uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    input_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    with st.spinner("Analyzing uploaded image..."):
        annotated, detections = run_detection(model, input_image, conf=confidence)

    if detections:
        st.session_state["history"].extend(
            [{"label": item["label"], "confidence": item["confidence"], "timestamp": datetime.now().strftime("%H:%M:%S")} for item in detections]
        )

elif mode == "Live Webcam":
    if WEBRTC_AVAILABLE:
        st.info("Live camera feed is enabled. The interface will display the latest annotated frame.")
        webrtc_streamer(
            key="fire-smoke-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: VideoProcessor(model),
            async_processing=True,
        )
        if LAST_LIVE_FRAME is not None:
            annotated = LAST_LIVE_FRAME
            detections = LAST_LIVE_DETECTIONS
            if detections:
                st.session_state["history"].extend(
                    [{"label": item["label"], "confidence": item["confidence"], "timestamp": datetime.now().strftime("%H:%M:%S")} for item in detections]
                )
    else:
        st.warning("WebRTC support is not available. Install streamlit-webrtc and av to enable webcam mode.")

elif mode == "Video File" and video_file is not None:
    st.info("Video-file mode is prepared for future integration with frame-by-frame analysis.")

render_metrics(detections)
render_alerts(detections, confidence)
render_detection_feed(annotated, detections, mode)
render_detection_table(detections)
render_footer()
