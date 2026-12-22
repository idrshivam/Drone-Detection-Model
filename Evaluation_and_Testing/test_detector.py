#!/usr/bin/env python3
"""
Drone & Aerial Target Detection Testing Suite
=============================================
Supports:
1. Live Laptop Camera (device 0)
2. Live Network IP Camera (e.g. http://192.0.0.4:8000/ or https://192.0.0.4:8000/)
3. File Upload & Inspection:
   - Full Image detection & preview
   - Full Video detection (frame-by-frame YOLO26s inference, H.264 browser playback & MP4 download)
4. Interactive Modern Web UI (default or --web)
5. Direct OpenCV Desktop Window mode (--source 0 or --source <url_or_file>)

# Default Model: Reannotation-resultsV1/drone_training/yolo26s_drone/weights/best.pt
# Target Class: UAV (Single Class)
"""

import os
import sys
import time
import argparse
import base64
import subprocess
import threading
import webbrowser
from pathlib import Path

import cv2
import numpy as np

# Ensure ultralytics is available
try:
    from ultralytics import YOLO
except ImportError:
    print("[-] ultralytics is required. Install via: pip install ultralytics")
    sys.exit(1)

# Ensure imageio_ffmpeg is available for high-compatibility browser MP4 encoding
try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = "ffmpeg"

# Directories
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "Reannotation-resultsV1" / "drone_training" / "yolo26s_drone" / "weights" / "best.pt"
FALLBACK_WEIGHTS = BASE_DIR / "V1Result" / "results" / "drone_training" / "yolo26s_drone" / "weights" / "best.pt"
PROCESSED_DIR = BASE_DIR / "runs" / "web_results"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Class color mapping (BGR)
CLASS_COLORS = {
    "uav": (0, 255, 128),         # Neon Mint / Emerald Green
    "drone": (0, 255, 128),
    "helicopter": (0, 165, 255),
    "airplane": (255, 128, 0),
}
DEFAULT_COLOR = (0, 255, 128)     # Neon Mint fallback


def get_model(weights_path=None):
    """Load and return the YOLO model."""
    if weights_path and Path(weights_path).exists():
        path = Path(weights_path)
    elif DEFAULT_WEIGHTS.exists():
        path = DEFAULT_WEIGHTS
    elif FALLBACK_WEIGHTS.exists():
        path = FALLBACK_WEIGHTS
    else:
        pts = list(BASE_DIR.glob("**/weights/best.pt"))
        if pts:
            path = pts[0]
        else:
            raise FileNotFoundError(f"Could not find model weights at {DEFAULT_WEIGHTS}")

    print(f"[+] Loading model from: {path}")
    model = YOLO(str(path))
    # Consolidate target classes to single-class 'UAV'
    if hasattr(model, 'model') and hasattr(model.model, 'names'):
        model.model.names = {0: "UAV", 1: "UAV", 2: "UAV"}
    print(f"[+] Model loaded successfully. Active Target Class: {model.names[0]}")
    return model


def resolve_stream_source(source):
    """
    Resolve camera or stream source.
    If it's an IP Webcam URL like http://192.0.0.4:8000/, test and auto-append /video if required.
    """
    if source is None:
        return 0, "Laptop Webcam (Device 0)"

    s = str(source).strip()
    if s.isdigit() or s == "0":
        return int(s), f"Camera Device {s}"

    # Handle Network URLs
    if s.startswith(("http://", "https://", "rtsp://")):
        cap = cv2.VideoCapture(s)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                return s, f"Network Stream ({s})"

        # If it's an IP Webcam root URL (like http://192.0.0.4:8000/), test common subpaths
        base = s.rstrip("/")
        for subpath in ["/video", "/videofeed", "/video_feed"]:
            cand = base + subpath
            cap = cv2.VideoCapture(cand)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    print(f"[+] Auto-detected active stream endpoint: {cand}")
                    return cand, f"IP Webcam ({cand})"

        # If HTTPS failed, try HTTP alternative
        if s.startswith("https://"):
            http_alt = "http://" + s[len("https://"):]
            resolved_alt, _ = resolve_stream_source(http_alt)
            if resolved_alt != http_alt:
                return resolved_alt, f"IP Stream ({resolved_alt})"

        return s, f"Network Stream ({s})"

    return s, f"File / Stream ({s})"


def draw_detections(frame, results, conf_threshold=0.25):
    """Draw styled HUD bounding boxes and classification tags on a frame."""
    h, w = frame.shape[:2]
    detections_summary = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            cls_id = int(box.cls[0])
            cls_name = r.names.get(cls_id, "UAV") if hasattr(r, 'names') and r.names else "UAV"
            if str(cls_name).lower() in ("drone", "helicopter", "airplane", "class 0", "0"):
                cls_name = "UAV"
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color = CLASS_COLORS.get(cls_name.lower(), DEFAULT_COLOR)

            # Draw target box with tactical corner brackets
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
            if corner_len > 0:
                cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 4)
                cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 4)
                cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 4)
                cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 4)
                cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 4)
                cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 4)
                cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 4)
                cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 4)

            # Target label badge
            label = f"{cls_name.upper()} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            cv2.rectangle(frame, (x1, badge_y1), (x1 + tw + 10, badge_y2), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 5, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (10, 10, 10),
                2,
                cv2.LINE_AA,
            )

            detections_summary.append({
                "class": cls_name,
                "confidence": round(conf, 3),
                "box": [x1, y1, x2, y2]
            })

    return frame, detections_summary


def process_video_file(model, input_path, output_path, conf=0.25):
    """
    Process an uploaded video file through YOLO26s frame-by-frame
    and produce an H.264 MP4 file for browser playback and download.
    """
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 120:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    temp_raw_out = output_path.with_name(f"temp_raw_{output_path.name}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(temp_raw_out), fourcc, fps, (width, height))

    frame_idx = 0
    t_start = time.time()
    class_counts = {"uav": 0}
    total_detections_count = 0
    frames_with_detections = 0

    print(f"[+] Processing video: {input_path.name} ({total_frames} frames, {width}x{height} @ {fps:.1f} FPS)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model.predict(frame, conf=conf, verbose=False)
        annotated, dets = draw_detections(frame, results, conf_threshold=conf)

        if dets:
            frames_with_detections += 1
            total_detections_count += len(dets)
            for d in dets:
                cname = d["class"].lower()
                class_counts[cname] = class_counts.get(cname, 0) + 1

        # Frame HUD
        cv2.putText(
            annotated,
            f"FRAME {frame_idx}/{total_frames} | DETECTIONS: {len(dets)}",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        out.write(annotated)

    cap.release()
    out.release()
    t_proc = time.time() - t_start
    avg_fps = frame_idx / max(1e-5, t_proc)

    print(f"[+] Processed {frame_idx} frames in {t_proc:.2f}s ({avg_fps:.1f} FPS). Encoding H.264 MP4...")

    # Transcode to H.264 (yuv420p) for 100% browser compatibility
    try:
        cmd = [
            FFMPEG_EXE, "-y",
            "-i", str(temp_raw_out),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "veryfast",
            "-movflags", "+faststart",
            str(output_path)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if temp_raw_out.exists():
            temp_raw_out.unlink()
    except Exception as e:
        print(f"[-] ffmpeg encoding warning: {e}. Falling back to raw MP4.")
        if temp_raw_out.exists():
            temp_raw_out.rename(output_path)

    print(f"[+] Video processing complete: {output_path}")

    return {
        "total_frames": frame_idx,
        "processing_time_sec": round(t_proc, 2),
        "processing_fps": round(avg_fps, 1),
        "frames_with_targets": frames_with_detections,
        "total_detections": total_detections_count,
        "class_counts": class_counts
    }


# ==============================================================================
# CLI Testing Mode (Direct OpenCV Window / File Processing)
# ==============================================================================
def run_cli_stream(model, source="0", conf=0.25, save_path=None):
    """Run detection directly using OpenCV GUI or video recorder."""
    actual_source, source_label = resolve_stream_source(source)
    print(f"[+] Connecting to video source: {source_label} ({actual_source})")

    cap = cv2.VideoCapture(actual_source)
    if not cap.isOpened():
        print(f"[-] Error: Could not open video source: {actual_source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_writer = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        print(f"[+] Recording video to: {save_path}")

    print("\n" + "="*60)
    print("🎥 LIVE DETECTOR RUNNING")
    print("   Controls inside video window:")
    print("   - 'q' or ESC : Quit")
    print("   - 'u'        : Open/Upload File Picker (Image or Video)")
    print("   - '1'        : Switch to Laptop Webcam (Device 0)")
    print("   - '2'        : Switch to IP Camera (http://192.0.0.4:8000/)")
    print("="*60 + "\n")

    prev_time = time.time()
    dropped_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            dropped_frames += 1
            if dropped_frames > 20:
                print("[-] Stream ended or connection lost.")
                break
            time.sleep(0.05)
            continue
        dropped_frames = 0

        t0 = time.time()
        results = model.predict(frame, conf=conf, verbose=False)
        infer_ms = (time.time() - t0) * 1000

        annotated, detections = draw_detections(frame, results, conf_threshold=conf)

        curr_time = time.time()
        fps_val = 1.0 / max(1e-5, (curr_time - prev_time))
        prev_time = curr_time

        # Draw HUD stats
        cv2.putText(
            annotated,
            f"{source_label} | FPS: {fps_val:.1f} | Latency: {infer_ms:.1f}ms | Targets: {len(detections)}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "[q] Quit  [u] Upload/Pick File  [1] Laptop Cam  [2] IP Cam (192.0.0.4:8000)",
            (16, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 128),
            2,
            cv2.LINE_AA,
        )

        if out_writer:
            out_writer.write(annotated)

        try:
            cv2.imshow("Drone & Aerial Detector [Press 'u' for File, 'q' to Quit]", annotated)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                break
            elif key == ord('1'):
                print("[+] Switching to Laptop Webcam (Device 0)...")
                cap.release()
                actual_source, source_label = resolve_stream_source("0")
                cap = cv2.VideoCapture(actual_source)
            elif key == ord('2'):
                print("[+] Switching to IP Camera (http://192.0.0.4:8000/)...")
                cap.release()
                actual_source, source_label = resolve_stream_source("http://192.0.0.4:8000/")
                cap = cv2.VideoCapture(actual_source)
            elif key == ord('u') or key == ord('o'):
                try:
                    res = subprocess.run(
                        ["zenity", "--file-selection", "--title=Select Drone/Vehicle Image or Video to Detect"],
                        capture_output=True, text=True
                    )
                    selected_file = res.stdout.strip()
                    if selected_file and Path(selected_file).exists():
                        print(f"\n[+] Processing file: {selected_file}")
                        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                        if Path(selected_file).suffix.lower() in img_exts:
                            run_cli_image(model, selected_file, conf=conf)
                        else:
                            cap.release()
                            actual_source = selected_file
                            source_label = Path(selected_file).name
                            cap = cv2.VideoCapture(actual_source)
                except Exception as e:
                    print(f"[-] File picker error: {e}")
        except Exception:
            pass

    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()


def run_cli_image(model, image_path, conf=0.25, save_path=None):
    """Run detection on a single image and save/display."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[-] Could not load image: {image_path}")
        return

    results = model.predict(img, conf=conf, verbose=False)
    annotated, detections = draw_detections(img, results, conf_threshold=conf)

    print(f"\n[+] Results for {image_path}:")
    print(f"    Total objects found: {len(detections)}")
    for i, d in enumerate(detections, 1):
        print(f"    #{i} {d['class'].upper()} (Confidence: {d['confidence']*100:.1f}%) at {d['box']}")

    out_file = save_path or f"detected_{Path(image_path).name}"
    cv2.imwrite(out_file, annotated)
    print(f"[+] Saved annotated output to: {out_file}")

    try:
        cv2.imshow("Detection Result (Press any key to close)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        pass


# ==============================================================================
# Web Application Testing Interface (Live Cam + IP Cam + Image & Video Upload)
# ==============================================================================
def launch_web_ui(model, initial_source="0", host="0.0.0.0", port=5000):
    """Launch interactive Flask Web UI."""
    try:
        from flask import Flask, render_template_string, Response, request, jsonify, send_from_directory
    except ImportError:
        print("[-] Flask is required for Web UI. Install via: pip install flask")
        return

    app = Flask(__name__)

    class CameraStream:
        def __init__(self, start_src="0"):
            self.lock = threading.Lock()
            self.raw_source = start_src
            self.actual_source, self.label = resolve_stream_source(start_src)
            self.cap = None
            self.conf = 0.25
            self.status_text = f"Connected to {self.label}"

        def set_source(self, new_src):
            with self.lock:
                self.raw_source = new_src
                resolved, label = resolve_stream_source(new_src)
                self.actual_source = resolved
                self.label = label
                if self.cap and self.cap.isOpened():
                    self.cap.release()
                self.cap = None
                self.status_text = f"Switched to {self.label}"
                print(f"[+] Web UI stream switched to: {self.label} ({self.actual_source})")

        def get_frame(self):
            with self.lock:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.actual_source)
                    if not self.cap.isOpened():
                        blank = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(blank, f"Connecting to {self.label}...", (40, 220),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
                        cv2.putText(blank, "Check if camera/network stream is active", (40, 260),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
                        _, buf = cv2.imencode('.jpg', blank)
                        return buf.tobytes(), []

                ret, frame = self.cap.read()
                if not ret:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(blank, f"Awaiting frames from {self.label}...", (50, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                    _, buf = cv2.imencode('.jpg', blank)
                    return buf.tobytes(), []

                t0 = time.time()
                results = model.predict(frame, conf=self.conf, verbose=False)
                dt = (time.time() - t0) * 1000
                annotated, dets = draw_detections(frame, results, conf_threshold=self.conf)

                # Draw HUD
                cv2.putText(
                    annotated,
                    f"SOURCE: {self.label} | Latency: {dt:.1f}ms | Targets: {len(dets)}",
                    (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return buf.tobytes(), dets

        def release(self):
            if self.cap and self.cap.isOpened():
                self.cap.release()

    camera_stream = CameraStream(start_src=initial_source)

    HTML_PAGE = r"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Drone Detection Testing Suite | Live Cam, IP Stream & Video Upload</title>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg: #090d16;
                --surface: rgba(18, 24, 38, 0.75);
                --surface-border: rgba(38, 208, 206, 0.25);
                --accent-cyan: #26d0ce;
                --accent-emerald: #10b981;
                --accent-amber: #f59e0b;
                --text-main: #f1f5f9;
                --text-muted: #94a3b8;
            }
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                background: radial-gradient(circle at 50% 0%, #151e34 0%, var(--bg) 85%);
                color: var(--text-main);
                font-family: 'Space Grotesk', sans-serif;
                min-height: 100vh;
                display: flex;
                flex-direction: column;
            }
            header {
                padding: 1.25rem 2.5rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid var(--surface-border);
                backdrop-filter: blur(12px);
                background: rgba(9, 13, 22, 0.85);
                position: sticky;
                top: 0;
                z-index: 100;
            }
            .brand {
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }
            .radar-icon {
                width: 28px;
                height: 28px;
                border: 2px solid var(--accent-cyan);
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .radar-icon::after {
                content: '';
                width: 6px;
                height: 6px;
                background: var(--accent-emerald);
                border-radius: 50%;
                box-shadow: 0 0 8px var(--accent-emerald);
            }
            .brand h1 {
                font-size: 1.3rem;
                font-weight: 700;
                background: linear-gradient(135deg, #fff 0%, var(--accent-cyan) 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .model-badge {
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.75rem;
                padding: 0.35rem 0.85rem;
                background: rgba(38, 208, 206, 0.1);
                border: 1px solid var(--accent-cyan);
                color: var(--accent-cyan);
                border-radius: 9999px;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            .live-dot {
                width: 7px;
                height: 7px;
                background: #10b981;
                border-radius: 50%;
                box-shadow: 0 0 8px #10b981;
                animation: pulse 1.5s infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; transform: scale(1); }
                50% { opacity: 0.4; transform: scale(0.85); }
            }
            main {
                flex: 1;
                max-width: 1400px;
                width: 100%;
                margin: 0 auto;
                padding: 2rem;
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
            }
            .tabs {
                display: flex;
                gap: 1rem;
                border-bottom: 1px solid rgba(255, 255, 255, 0.1);
                padding-bottom: 0.75rem;
            }
            .tab-btn {
                background: none;
                border: none;
                color: var(--text-muted);
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.05rem;
                font-weight: 600;
                padding: 0.65rem 1.5rem;
                border-radius: 8px;
                cursor: pointer;
                transition: all 0.2s ease;
                display: flex;
                align-items: center;
                gap: 0.6rem;
            }
            .tab-btn:hover {
                color: var(--text-main);
                background: rgba(255, 255, 255, 0.05);
            }
            .tab-btn.active {
                color: var(--bg);
                background: var(--accent-cyan);
                box-shadow: 0 0 16px rgba(38, 208, 206, 0.35);
            }
            .tab-content { display: none; }
            .tab-content.active { display: grid; grid-template-columns: 1fr 350px; gap: 1.5rem; }
            @media (max-width: 1024px) {
                .tab-content.active { grid-template-columns: 1fr; }
            }
            .view-panel {
                background: var(--surface);
                border: 1px solid var(--surface-border);
                border-radius: 16px;
                padding: 1.25rem;
                display: flex;
                flex-direction: column;
                gap: 1rem;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
                backdrop-filter: blur(8px);
            }
            .video-container {
                position: relative;
                width: 100%;
                min-height: 480px;
                background: #000;
                border-radius: 12px;
                overflow: hidden;
                display: flex;
                align-items: center;
                justify-content: center;
                border: 1px solid rgba(255, 255, 255, 0.08);
            }
            .video-container img, .video-container video {
                max-width: 100%;
                max-height: 580px;
                width: auto;
                height: auto;
                object-fit: contain;
                display: block;
            }
            .stream-source-bar {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 12px;
                padding: 1rem;
                display: flex;
                flex-direction: column;
                gap: 0.75rem;
            }
            .source-chips {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
            }
            .chip-btn {
                background: rgba(255, 255, 255, 0.06);
                border: 1px solid rgba(255, 255, 255, 0.12);
                color: var(--text-main);
                font-family: 'Space Grotesk', sans-serif;
                font-size: 0.85rem;
                padding: 0.4rem 0.85rem;
                border-radius: 9999px;
                cursor: pointer;
                transition: all 0.2s ease;
                display: flex;
                align-items: center;
                gap: 0.4rem;
            }
            .chip-btn:hover {
                border-color: var(--accent-cyan);
                background: rgba(38, 208, 206, 0.1);
            }
            .chip-btn.active {
                background: rgba(38, 208, 206, 0.2);
                border-color: var(--accent-cyan);
                color: var(--accent-cyan);
                font-weight: 600;
            }
            .custom-url-form {
                display: flex;
                gap: 0.5rem;
            }
            .custom-url-input {
                flex: 1;
                background: rgba(0, 0, 0, 0.4);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 8px;
                padding: 0.5rem 0.85rem;
                color: #fff;
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.85rem;
                outline: none;
            }
            .custom-url-input:focus {
                border-color: var(--accent-cyan);
            }
            .controls-panel {
                background: var(--surface);
                border: 1px solid var(--surface-border);
                border-radius: 16px;
                padding: 1.5rem;
                display: flex;
                flex-direction: column;
                gap: 1.25rem;
                height: fit-content;
            }
            .section-title {
                font-size: 0.85rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: var(--accent-cyan);
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            .control-group {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
            }
            .control-label {
                font-size: 0.85rem;
                color: var(--text-muted);
                display: flex;
                justify-content: space-between;
            }
            .slider {
                -webkit-appearance: none;
                width: 100%;
                height: 6px;
                border-radius: 3px;
                background: rgba(255, 255, 255, 0.15);
                outline: none;
            }
            .slider::-webkit-slider-thumb {
                -webkit-appearance: none;
                width: 16px;
                height: 16px;
                border-radius: 50%;
                background: var(--accent-cyan);
                cursor: pointer;
                box-shadow: 0 0 10px var(--accent-cyan);
            }
            .stat-card {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 10px;
                padding: 0.85rem 1rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .stat-card .label { font-size: 0.8rem; color: var(--text-muted); }
            .stat-card .val { font-family: 'JetBrains Mono', monospace; font-size: 1.1rem; font-weight: 700; color: #fff; }
            .class-legend {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
                font-size: 0.85rem;
            }
            .legend-item {
                display: flex;
                align-items: center;
                gap: 0.6rem;
            }
            .legend-color {
                width: 12px;
                height: 12px;
                border-radius: 3px;
            }
            .upload-dropzone {
                border: 2px dashed rgba(38, 208, 206, 0.4);
                border-radius: 12px;
                padding: 3.5rem 1.5rem;
                text-align: center;
                cursor: pointer;
                transition: all 0.2s;
                background: rgba(38, 208, 206, 0.02);
            }
            .upload-dropzone:hover, .upload-dropzone.dragover {
                border-color: var(--accent-cyan);
                background: rgba(38, 208, 206, 0.08);
            }
            .btn {
                background: linear-gradient(135deg, var(--accent-cyan) 0%, #1a9c9b 100%);
                color: #051019;
                font-family: 'Space Grotesk', sans-serif;
                font-weight: 700;
                border: none;
                padding: 0.6rem 1.25rem;
                border-radius: 8px;
                cursor: pointer;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 0.5rem;
                font-size: 0.9rem;
                transition: transform 0.15s, box-shadow 0.15s;
            }
            .btn:hover {
                transform: translateY(-1px);
                box-shadow: 0 4px 16px rgba(38, 208, 206, 0.4);
            }
            .btn-outline {
                background: transparent;
                border: 1px solid var(--accent-cyan);
                color: var(--accent-cyan);
            }
            .btn-outline:hover {
                background: rgba(38, 208, 206, 0.1);
            }
            .dets-list {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
                max-height: 240px;
                overflow-y: auto;
            }
            .det-item {
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.8rem;
                background: rgba(255, 255, 255, 0.04);
                padding: 0.5rem 0.75rem;
                border-radius: 6px;
                border-left: 3px solid var(--accent-cyan);
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .spinner {
                width: 44px;
                height: 44px;
                border: 4px solid rgba(38, 208, 206, 0.2);
                border-top-color: var(--accent-cyan);
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
            }
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <header>
            <div class="brand">
                <div class="radar-icon"></div>
                <div>
                    <h1>AERIAL DETECT 26S</h1>
                    <div style="font-size: 0.75rem; color: var(--text-muted);">Real-Time UAV Detection & Aerial Surveillance Suite</div>
                </div>
            </div>
            <div class="model-badge">
                <span class="live-dot"></span>
                <span>YOLO26s (Reannotated) · mAP@50: 95.94% · Target: UAV</span>
            </div>
        </header>

        <main>
            <!-- Navigation Tabs -->
            <div class="tabs">
                <button class="tab-btn active" onclick="switchTab('cam')">
                    📹 Live Video Feed (Laptop & IP Cam)
                </button>
                <button class="tab-btn" onclick="switchTab('upload')">
                    📁 Upload File & Check (Image / Video)
                </button>
            </div>

            <!-- TAB 1: Live Video Feed (Laptop + IP Camera) -->
            <div id="tab-cam" class="tab-content active">
                <div class="view-panel">
                    <div class="video-container">
                        <img id="liveFeed" src="/video_feed" alt="Live Feed" style="width:100%; height:100%;">
                    </div>

                    <!-- Stream Source Switcher -->
                    <div class="stream-source-bar">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; font-weight:600; color:var(--accent-cyan);">📡 Switch Video Source:</span>
                            <span id="activeSourceBadge" style="font-family:'JetBrains Mono'; font-size:0.75rem; color:var(--accent-emerald);">● Connected</span>
                        </div>
                        <div class="source-chips">
                            <button class="chip-btn" id="chip-laptop" onclick="selectSource('0')">
                                💻 Laptop Webcam (0)
                            </button>
                            <button class="chip-btn" id="chip-ip-http" onclick="selectSource('http://192.0.0.4:8000/')">
                                📱 IP Cam: http://192.0.0.4:8000/
                            </button>
                            <button class="chip-btn" id="chip-ip-https" onclick="selectSource('https://192.0.0.4:8000/')">
                                🔒 IP Cam: https://192.0.0.4:8000/
                            </button>
                        </div>
                        <div class="custom-url-form">
                            <input type="text" id="customUrlInput" class="custom-url-input" placeholder="Or enter custom URL/RTSP (e.g. http://192.0.0.4:8000/video)">
                            <button class="btn" onclick="applyCustomUrl()">Connect Stream</button>
                        </div>
                    </div>

                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span id="sourceStatusMsg" style="font-size:0.8rem; color:var(--text-muted); font-family:'JetBrains Mono';">
                            Active Stream: {{ initial_label }}
                        </span>
                        <div style="display:flex; gap:0.5rem;">
                            <button class="btn btn-outline" onclick="restartStream()">🔄 Reconnect</button>
                            <button class="btn" id="streamToggleBtn" onclick="toggleStream()">⏸ Pause</button>
                        </div>
                    </div>
                </div>

                <div class="controls-panel">
                    <div class="section-title">Detection Thresholds</div>
                    <div class="control-group">
                        <div class="control-label">
                            <span>Confidence Threshold</span>
                            <span id="confDisplay" style="font-family:'JetBrains Mono'; color:var(--accent-cyan);">0.25</span>
                        </div>
                        <input type="range" class="slider" id="confSlider" min="0.05" max="0.95" step="0.05" value="0.25" oninput="updateConf(this.value)">
                    </div>

                    <div class="section-title">Target Class & HUD</div>
                    <div class="class-legend">
                        <div class="legend-item">
                            <span class="legend-color" style="background:#10b981;"></span>
                            <span style="font-weight:600; color:#fff;">UAV (Unmanned Aerial Vehicle)</span>
                        </div>
                    </div>

                    <div class="section-title">Telemetry & Model</div>
                    <div class="stat-card">
                        <span class="label">Architecture</span>
                        <span class="val">YOLO26s</span>
                    </div>
                    <div class="stat-card">
                        <span class="label">Input Res</span>
                        <span class="val">640 × 640</span>
                    </div>
                    <div class="stat-card">
                        <span class="label">Validation mAP@50</span>
                        <span class="val">95.94%</span>
                    </div>
                </div>
            </div>

            <!-- TAB 2: Upload File & Check (Image / Video) -->
            <div id="tab-upload" class="tab-content">
                <div class="view-panel">
                    <div class="upload-dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">📥</div>
                        <div style="font-size: 1.2rem; font-weight: 600; margin-bottom: 0.35rem;">
                            Drop an Image or Video here, or click to browse
                        </div>
                        <div style="font-size: 0.85rem; color: var(--text-muted);">
                            Supported: Images (JPG, PNG, WEBP) & Videos (MP4, AVI, MOV, MKV, WEBM)
                        </div>
                        <input type="file" id="fileInput" accept="image/*,video/*" style="display:none;" onchange="handleFileSelect(event)">
                    </div>

                    <div class="video-container" id="uploadResultContainer" style="display:none;">
                        <img id="uploadResultImg" style="display:none;" alt="Result">
                        <video id="uploadResultVideo" controls style="display:none;" width="100%"></video>
                    </div>

                    <div id="uploadActions" style="display:none; justify-content:space-between; align-items:center;">
                        <span id="inferTimeMsg" style="font-size:0.85rem; color:var(--accent-cyan); font-family:'JetBrains Mono';"></span>
                        <div style="display:flex; gap:0.5rem;">
                            <button class="btn btn-outline" onclick="resetUpload()">📁 Upload Another File</button>
                            <a id="downloadLink" class="btn" download="detection_result.mp4">💾 Download Processed File</a>
                        </div>
                    </div>
                </div>

                <div class="controls-panel">
                    <div class="section-title">Upload Settings</div>
                    <div class="control-group">
                        <div class="control-label">
                            <span>Confidence Threshold</span>
                            <span id="uploadConfDisplay" style="font-family:'JetBrains Mono'; color:var(--accent-cyan);">0.25</span>
                        </div>
                        <input type="range" class="slider" id="uploadConfSlider" min="0.05" max="0.95" step="0.05" value="0.25" oninput="document.getElementById('uploadConfDisplay').innerText = this.value">
                    </div>

                    <div class="section-title">Detection Summary</div>
                    <div class="stat-card">
                        <span class="label">Targets Found</span>
                        <span class="val" id="detCount">0</span>
                    </div>

                    <div class="section-title">Target Breakdown</div>
                    <div class="dets-list" id="detsList">
                        <div style="color:var(--text-muted); font-size:0.8rem; text-align:center; padding:1.5rem 0;">
                            Upload an image or video to inspect detected aerial targets.
                        </div>
                    </div>
                </div>
            </div>
        </main>

        <script>
            let currentConf = 0.25;
            let streamActive = true;

            function switchTab(tab) {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                if (tab === 'cam') {
                    document.querySelector('.tabs button:nth-child(1)').classList.add('active');
                    document.getElementById('tab-cam').classList.add('active');
                } else {
                    document.querySelector('.tabs button:nth-child(2)').classList.add('active');
                    document.getElementById('tab-upload').classList.add('active');
                }
            }

            function updateConf(val) {
                currentConf = parseFloat(val);
                document.getElementById('confDisplay').innerText = val;
                fetch(`/set_conf?conf=${val}`);
            }

            async function selectSource(src) {
                document.getElementById('activeSourceBadge').innerText = "⏳ Connecting...";
                document.getElementById('sourceStatusMsg').innerText = "Switching to: " + src;
                document.querySelectorAll('.chip-btn').forEach(c => c.classList.remove('active'));

                if (src === '0') document.getElementById('chip-laptop').classList.add('active');
                if (src.includes('http://')) document.getElementById('chip-ip-http').classList.add('active');
                if (src.includes('https://')) document.getElementById('chip-ip-https').classList.add('active');

                try {
                    const res = await fetch(`/set_source?source=${encodeURIComponent(src)}`);
                    const data = await res.json();
                    document.getElementById('sourceStatusMsg').innerText = "Active Stream: " + data.label;
                    document.getElementById('activeSourceBadge').innerText = "● Connected";
                    restartStream();
                } catch(e) {
                    alert("Failed to switch source: " + e);
                }
            }

            function applyCustomUrl() {
                const val = document.getElementById('customUrlInput').value.trim();
                if (val) selectSource(val);
            }

            function toggleStream() {
                const img = document.getElementById('liveFeed');
                const btn = document.getElementById('streamToggleBtn');
                if (streamActive) {
                    img.src = "";
                    btn.innerText = "▶ Resume";
                    streamActive = false;
                } else {
                    img.src = "/video_feed?" + new Date().getTime();
                    btn.innerText = "⏸ Pause";
                    streamActive = true;
                }
            }

            function restartStream() {
                const img = document.getElementById('liveFeed');
                img.src = "/video_feed?" + new Date().getTime();
                streamActive = true;
                document.getElementById('streamToggleBtn').innerText = "⏸ Pause";
            }

            // Drag and Drop Upload
            const dropzone = document.getElementById('dropzone');
            ['dragenter', 'dragover'].forEach(name => {
                dropzone.addEventListener(name, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
            });
            ['dragleave', 'drop'].forEach(name => {
                dropzone.addEventListener(name, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); });
            });
            dropzone.addEventListener('drop', (e) => {
                const files = e.dataTransfer.files;
                if (files.length > 0) uploadFile(files[0]);
            });

            function handleFileSelect(e) {
                if (e.target.files.length > 0) {
                    uploadFile(e.target.files[0]);
                }
            }

            function resetUpload() {
                document.getElementById('dropzone').style.display = 'block';
                document.getElementById('uploadResultContainer').style.display = 'none';
                document.getElementById('uploadResultImg').style.display = 'none';
                document.getElementById('uploadResultVideo').style.display = 'none';
                document.getElementById('uploadResultVideo').pause();
                document.getElementById('uploadResultVideo').src = '';
                document.getElementById('uploadActions').style.display = 'none';
                document.getElementById('fileInput').value = '';
                document.getElementById('detCount').innerText = '0';
                document.getElementById('detsList').innerHTML = '<div style="color:var(--text-muted); font-size:0.8rem; text-align:center; padding:1.5rem 0;">Upload an image or video to inspect detected aerial targets.</div>';
                
                dropzone.innerHTML = `
                    <div style="font-size: 3rem; margin-bottom: 0.5rem;">📥</div>
                    <div style="font-size: 1.2rem; font-weight: 600; margin-bottom: 0.35rem;">
                        Drop an Image or Video here, or click to browse
                    </div>
                    <div style="font-size: 0.85rem; color: var(--text-muted);">
                        Supported: Images (JPG, PNG, WEBP) & Videos (MP4, AVI, MOV, MKV, WEBM)
                    </div>
                `;
            }

            async function uploadFile(file) {
                const formData = new FormData();
                formData.append('file', file);
                const conf = document.getElementById('uploadConfSlider').value;
                formData.append('conf', conf);

                const isVideo = file.type.startsWith('video/') || /\.(mp4|avi|mov|mkv|webm)$/i.test(file.name);

                if (isVideo) {
                    dropzone.innerHTML = `
                        <div style="padding:2.5rem; display:flex; flex-direction:column; align-items:center; gap:1.2rem;">
                            <div class="spinner"></div>
                            <div style="font-size:1.15rem; font-weight:700; color:var(--accent-cyan);">
                                Processing Video: ${file.name}
                            </div>
                            <div style="font-size:0.85rem; color:var(--text-muted); max-width:480px; line-height:1.5;">
                                Running YOLO26s aerial target detection frame-by-frame and encoding browser-compatible H.264 video output... This may take a moment depending on length.
                            </div>
                        </div>`;
                } else {
                    dropzone.innerHTML = `<div style="padding:2rem;">⏳ Processing ${file.name}... Running YOLO26s inference...</div>`;
                }

                try {
                    const res = await fetch('/upload', { method: 'POST', body: formData });
                    const data = await res.json();

                    if (!data.success) {
                        alert("Error: " + data.error);
                        resetUpload();
                        return;
                    }

                    dropzone.style.display = 'none';
                    const container = document.getElementById('uploadResultContainer');
                    const img = document.getElementById('uploadResultImg');
                    const vid = document.getElementById('uploadResultVideo');
                    const actions = document.getElementById('uploadActions');
                    const dlLink = document.getElementById('downloadLink');

                    container.style.display = 'flex';
                    actions.style.display = 'flex';

                    if (data.type === 'video') {
                        // Show Processed Video
                        img.style.display = 'none';
                        vid.style.display = 'block';
                        vid.src = data.video_url;
                        vid.load();
                        vid.play().catch(() => {});

                        dlLink.href = data.video_url;
                        dlLink.download = "processed_" + file.name;
                        dlLink.innerHTML = "💾 Download Processed Video (MP4)";

                        document.getElementById('inferTimeMsg').innerText = 
                            `⚡ Video Complete: ${data.stats.total_frames} frames in ${data.stats.processing_time_sec}s (${data.stats.processing_fps} FPS)`;
                        document.getElementById('detCount').innerText = data.stats.total_detections;

                        // Target Breakdown
                        const counts = data.stats.class_counts;
                        const uavHits = counts.uav || counts.drone || data.stats.total_detections || 0;
                        document.getElementById('detsList').innerHTML = `
                            <div class="det-item">
                                <span style="font-weight:600;">🛸 UAV TARGETS</span>
                                <span style="color:#10b981; font-weight:700;">${uavHits} detections</span>
                            </div>
                            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:0.5rem; text-align:center;">
                                ${data.stats.frames_with_targets} of ${data.stats.total_frames} frames had targets detected.
                            </div>
                        `;

                    } else {
                        // Show Processed Image
                        vid.style.display = 'none';
                        img.style.display = 'block';
                        img.src = data.annotated_image;

                        dlLink.href = data.annotated_image;
                        dlLink.download = "detected_" + file.name;
                        dlLink.innerHTML = "💾 Download Annotated Image";

                        document.getElementById('inferTimeMsg').innerText = 
                            `⚡ Latency: ${data.latency_ms.toFixed(1)}ms | Found: ${data.detections.length} target(s)`;
                        document.getElementById('detCount').innerText = data.detections.length;

                        const list = document.getElementById('detsList');
                        if (data.detections.length === 0) {
                            list.innerHTML = `<div style="color:var(--text-muted); font-size:0.8rem; text-align:center; padding:1rem;">No targets detected above confidence ${conf}.</div>`;
                        } else {
                            list.innerHTML = data.detections.map(d => `
                                <div class="det-item">
                                    <span style="font-weight:600; text-transform:uppercase;">${d.class}</span>
                                    <span style="color:var(--accent-cyan); font-weight:700;">${(d.confidence * 100).toFixed(1)}%</span>
                                </div>
                            `).join('');
                        }
                    }

                } catch (err) {
                    alert("Upload error: " + err);
                    resetUpload();
                }
            }
        </script>
    </body>
    </html>
    """

    @app.route('/')
    def index():
        return render_template_string(HTML_PAGE, initial_label=camera_stream.label)

    @app.route('/set_conf')
    def set_conf():
        new_conf = request.args.get('conf', 0.25, type=float)
        camera_stream.conf = new_conf
        return jsonify({"status": "ok", "conf": new_conf})

    @app.route('/set_source')
    def set_source():
        new_source = request.args.get('source', '0')
        camera_stream.set_source(new_source)
        return jsonify({
            "status": "ok",
            "source": camera_stream.actual_source,
            "label": camera_stream.label
        })

    @app.route('/video_feed')
    def video_feed():
        def generate():
            while True:
                frame_bytes, _ = camera_stream.get_frame()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.03)  # ~30 FPS limit
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/video_result/<filename>')
    def serve_video_result(filename):
        return send_from_directory(str(PROCESSED_DIR), filename, mimetype='video/mp4')

    @app.route('/upload', methods=['POST'])
    def upload_file():
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"})

        file = request.files['file']
        filename = file.filename
        conf = request.form.get('conf', 0.25, type=float)

        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
        file_ext = Path(filename).suffix.lower()

        if file_ext in video_exts:
            # Process Video File!
            unique_id = int(time.time() * 1000)
            in_path = PROCESSED_DIR / f"input_{unique_id}{file_ext}"
            out_path = PROCESSED_DIR / f"processed_{unique_id}.mp4"
            file.save(str(in_path))

            try:
                stats = process_video_file(model, in_path, out_path, conf=conf)
                if in_path.exists():
                    in_path.unlink()

                return jsonify({
                    "success": True,
                    "type": "video",
                    "filename": out_path.name,
                    "video_url": f"/video_result/{out_path.name}",
                    "stats": stats
                })
            except Exception as e:
                return jsonify({"success": False, "error": f"Video processing error: {e}"})

        else:
            # Process Image File!
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img is None:
                return jsonify({"success": False, "error": "Could not decode uploaded file as image or video"})

            t0 = time.time()
            results = model.predict(img, conf=conf, verbose=False)
            latency = (time.time() - t0) * 1000

            annotated, detections = draw_detections(img, results, conf_threshold=conf)

            _, encoded = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
            b64 = "data:image/jpeg;base64," + base64.b64encode(encoded).decode('utf-8')

            return jsonify({
                "success": True,
                "type": "image",
                "latency_ms": latency,
                "detections": detections,
                "annotated_image": b64
            })

    print(f"\n" + "="*70)
    print(f"🚀 DRONE DETECTION LIVE WEB TESTING SERVER RUNNING")
    print(f"   URL: http://localhost:{port} (or http://127.0.0.1:{port})")
    print(f"   Opening web interface in your browser...")
    print(f"="*70 + "\n")

    threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    app.run(host=host, port=port, debug=False, threaded=True)


# ==============================================================================
# Main Entry Point
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Drone & Aerial Target Detection Testing Suite")
    parser.add_argument("--source", type=str, default=None,
                        help="Input source: '0' for laptop cam, IP stream URL (e.g. http://192.0.0.4:8000/), file path, or empty for Web UI")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to custom model weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save output video/image")
    parser.add_argument("--web", action="store_true",
                        help="Launch interactive Web UI")
    parser.add_argument("--port", type=int, default=5000,
                        help="Port for Web UI (default: 5000)")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host for Web UI (default: 0.0.0.0)")

    args = parser.parse_args()

    # Load model
    model = get_model(args.weights)

    # CLI mode if --source is explicitly given and --web is not specified
    if args.source is not None and not args.web:
        source = args.source
        if source.isdigit() or source == "0" or source.startswith(("http://", "https://", "rtsp://")):
            run_cli_stream(model, source=source, conf=args.conf, save_path=args.save)
        else:
            p = Path(source)
            if not p.exists():
                print(f"[-] Source file does not exist: {source}")
                sys.exit(1)
            img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            if p.suffix.lower() in img_exts:
                print(f"[+] Processing image: {source}...")
                run_cli_image(model, p, conf=args.conf, save_path=args.save)
            else:
                print(f"[+] Processing video: {source}...")
                run_cli_stream(model, source=source, conf=args.conf, save_path=args.save)
    else:
        # Default: Launch rich interactive Web UI
        init_src = args.source if args.source else "0"
        launch_web_ui(model, initial_source=init_src, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
