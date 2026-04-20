import os
import uuid
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

import imageio
import imageio_ffmpeg


# -----------------------------
# Detection helpers
# -----------------------------
def detections_all(result):
    """
    Return ALL detections from a YOLO result as:
    [(cls_id, conf, (x1,y1,x2,y2)), ...]
    """
    dets = []
    if result.boxes is None or len(result.boxes) == 0:
        return dets

    for b in result.boxes:
        cls_id = int(b.cls)
        conf = float(b.conf)
        xyxy = b.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = map(int, xyxy.tolist())
        dets.append((cls_id, conf, (x1, y1, x2, y2)))

    # Sort by confidence descending (nice for display)
    dets.sort(key=lambda x: x[1], reverse=True)
    return dets


def detections_one_per_class(result):
    """
    Keep ONE best detection per class (highest confidence).
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []

    best = {}
    for b in result.boxes:
        cls_id = int(b.cls)
        conf = float(b.conf)
        xyxy = b.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = map(int, xyxy.tolist())
        if (cls_id not in best) or (conf > best[cls_id][0]):
            best[cls_id] = (conf, (x1, y1, x2, y2))

    # stable order by class id
    return [(cls_id, best[cls_id][0], best[cls_id][1]) for cls_id in sorted(best.keys())]


def draw_boxes(img_bgr, detections, names):
    for cls_id, conf, (x1, y1, x2, y2) in detections:
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{names.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.putText(
            img_bgr,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return img_bgr


def process_video(input_path, output_path, model, conf_thres, iou_thres, max_det, keep_one_per_class):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video file")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()

    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )

    progress = st.progress(0)
    frame_i = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO inference (CPU-friendly)
            results = model(
                frame,
                conf=conf_thres,
                iou=iou_thres,
                max_det=max_det,
                verbose=False
            )

            if keep_one_per_class:
                dets = detections_one_per_class(results[0])
            else:
                dets = detections_all(results[0])

            frame = draw_boxes(frame, dets, model.names)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            writer.append_data(frame_rgb)

            frame_i += 1
            if total > 0:
                progress.progress(min(1.0, frame_i / total))
    finally:
        cap.release()
        writer.close()
        progress.progress(1.0)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Object Detection (Person/Car/Cat)", layout="wide")
st.title("Real-Time Object Detection Web App")

project_dir = Path(__file__).resolve().parent
default_model_path = project_dir / "models" / "person_car_cat.pt"
outputs_dir = project_dir / "outputs"
outputs_dir.mkdir(exist_ok=True)

st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model path (.pt)", value=str(default_model_path))

conf_thres = st.sidebar.slider("Confidence threshold", 0.05, 1.0, 0.30, 0.05)

# Add IOU + max_det (these help you see more boxes)
iou_thres = st.sidebar.slider("NMS IoU threshold", 0.10, 0.95, 0.45, 0.05)
max_det = st.sidebar.slider("Max detections per image", 1, 500, 300, 10)

keep_one_per_class = st.sidebar.toggle(
    "Keep ONE instance per class (highest confidence)",
    value=False
)

mode = st.sidebar.radio("Mode", ["Image", "Video"])

st.caption(
    "Classes: Person, Car, Cat | "
    + ("Rule: keep **one** instance per class (highest confidence)." if keep_one_per_class else "Rule: show **ALL** detections.")
)

@st.cache_resource
def load_model(path):
    return YOLO(path)

try:
    model = load_model(model_path)
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

if mode == "Image":
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if up:
        image = Image.open(up).convert("RGB")
        img_rgb = np.array(image)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        results = model(
            img_bgr,
            conf=conf_thres,
            iou=iou_thres,
            max_det=max_det,
            verbose=False
        )

        dets = detections_one_per_class(results[0]) if keep_one_per_class else detections_all(results[0])

        out_bgr = draw_boxes(img_bgr.copy(), dets, model.names)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(img_rgb, use_container_width=True)
        with col2:
            st.subheader("Detected")
            st.image(out_rgb, use_container_width=True)

        st.subheader("Detections")
        if dets:
            for cls_id, conf, (x1, y1, x2, y2) in dets:
                st.write(f"- {model.names.get(cls_id, cls_id)} | conf={conf:.3f} | box={[x1, y1, x2, y2]}")
        else:
            st.write("No detections above the threshold.")
else:
    up = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    if up:
        unique = uuid.uuid4().hex
        in_path = outputs_dir / f"input_{unique}_{up.name}"
        out_path = outputs_dir / f"output_{unique}.mp4"

        in_path.write_bytes(up.read())

        st.info("Processing video... (this may take a bit)")
        try:
            process_video(in_path, out_path, model, conf_thres, iou_thres, max_det, keep_one_per_class)
        except Exception as e:
            st.error(f"Video processing failed: {e}")
            st.stop()

        st.success("Done!")
        st.video(out_path.read_bytes())
