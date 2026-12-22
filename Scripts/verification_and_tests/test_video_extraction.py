#!/usr/bin/env python3
"""
Test extraction and bounding-box alignment for Drone-detection-dataset-master:
Tests 1 Drone (V), 1 Helicopter (V), 1 Airplane (V), 1 Drone (IR).
Saves visual verification frames into the brain artifacts directory.
"""

import os
import cv2
import numpy as np
from mcos_decoder import load_groundtruth

CLASS_MAP = {
    "DRONE": (0, "drone", (0, 255, 0)),
    "HELICOPTER": (1, "helicopter", (255, 180, 0)),
    "AIRPLANE": (2, "airplane", (0, 100, 255)),
    "BIRD": (None, "bird_negative", (0, 200, 255))
}

def test_video(stream_dir, prefix, category, frame_num=50):
    mat_file = f"{prefix}_{category}_001_LABELS.mat"
    mp4_file = f"{prefix}_{category}_001.mp4"
    
    mat_path = os.path.join(stream_dir, mat_file)
    mp4_path = os.path.join(stream_dir, mp4_file)
    
    if not os.path.exists(mat_path) or not os.path.exists(mp4_path):
        print(f"[!] Not found: {mat_path} or {mp4_path}")
        return None
        
    bboxes = load_groundtruth(mat_path)
    cap = cv2.VideoCapture(mp4_path)
    
    # Read target frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        print(f"[!] Failed to read frame {frame_num} from {mp4_file}")
        return None
        
    img_h, img_w = frame.shape[:2]
    bbox = bboxes[frame_num] if frame_num < len(bboxes) else None
    
    cls_id, cls_name, color = CLASS_MAP.get(category, (0, "drone", (0, 255, 0)))
    
    vis = frame.copy()
    if bbox is not None and cls_id is not None:
        x, y, w, h = bbox
        # MATLAB 1-based top-left pixel
        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + w))
        y2 = int(round(y + h))
        
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label_text = f"{cls_name} ({cls_id})"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
        cv2.putText(vis, label_text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
    header = np.zeros((45, vis.shape[1], 3), dtype=np.uint8)
    header[:] = (35, 35, 35)
    cv2.putText(header, f"Video: {mp4_file} (Frame #{frame_num})", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    status_text = f"Class: {cls_name} | BBox: {bbox}" if bbox else "Target Absent / Clean Background"
    cv2.putText(header, status_text, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    
    combined = np.vstack([header, vis])
    return combined

def main():
    base_data = "newDatasets/Drone-detection-dataset-master/Data"
    v_dir = os.path.join(base_data, "Video_V")
    ir_dir = os.path.join(base_data, "Video_IR")
    
    tests = [
        (v_dir, "V", "DRONE", 50),
        (v_dir, "V", "HELICOPTER", 50),
        (v_dir, "V", "AIRPLANE", 50),
        (ir_dir, "IR", "DRONE", 50),
    ]
    
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    panels = []
    for s_dir, prefix, cat, fn in tests:
        panel = test_video(s_dir, prefix, cat, fn)
        if panel is not None:
            resized = cv2.resize(panel, (640, 480))
            panels.append(resized)
            
    if len(panels) == 4:
        row1 = np.hstack([panels[0], panels[1]])
        row2 = np.hstack([panels[2], panels[3]])
        grid = np.vstack([row1, row2])
        grid_out = os.path.join(art_dir, "video_dataset_test_grid.jpg")
        cv2.imwrite(grid_out, grid)
        print(f"[✓] Saved test verification grid: {grid_out}")

if __name__ == "__main__":
    main()
