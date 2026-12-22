#!/usr/bin/env python3
"""
Visual verification for newly standardized bird-vs-drone datasets:
Plots bounding boxes on drones (class 0, green) and confirms clean background on bird images.
"""

import os
import random
import cv2
import numpy as np

def draw_boxes(img, label_path):
    h, w = img.shape[:2]
    if not os.path.exists(label_path):
        return img, []
    
    with open(label_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
        
    boxes = []
    for line in lines:
        parts = line.split()
        if len(parts) == 5:
            cls_id = int(parts[0])
            xc = float(parts[1]) * w
            yc = float(parts[2]) * h
            bw = float(parts[3]) * w
            bh = float(parts[4]) * h
            
            x1 = int(round(xc - bw / 2.0))
            y1 = int(round(yc - bh / 2.0))
            x2 = int(round(xc + bw / 2.0))
            y2 = int(round(yc + bh / 2.0))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"drone ({cls_id})"
            
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), (0, 255, 0), -1)
            cv2.putText(img, label_text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            boxes.append((cls_id, x1, y1, x2, y2))
    return img, boxes

def main():
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    samples = [
        ("drone-vs-bird.v1i.yolo26", "train", "video18_70_JPEG_jpg.rf.846f72a4271019fce51a83ba562da682.jpg", "Target DRONE (Class 0)"),
        ("drone-vs-bird.v1i.yolo26", "train", "BirdsFlying_1944_jpg.rf.4d52b3546a254114578ce29cb1a3210a.jpg", "Negative BIRD (0 bytes)"),
        ("DroneVSbirds2-YOLO26", "train", "IR_BIRD_012_frame108_jpg.rf.be09b2089d31559e893afe2ac84dd144.jpg", "Thermal BIRD Negative (0 bytes)"),
        ("DroneVSbirds-YOLO26", "train", "DRONE_001584_jpg.rf.b8bb0279373c2121dea6190d2451d398.jpg", "Target DRONE (Class 0)")
    ]
    
    target_w, target_h = 640, 480
    panels = []
    
    for idx, (ds, split, img_name, desc) in enumerate(samples, 1):
        img_p = os.path.join("newDatasets", ds, split, "images", img_name)
        stem = os.path.splitext(img_name)[0]
        lbl_p = os.path.join("newDatasets", ds, split, "labels", stem + ".txt")
        
        raw = cv2.imread(img_p)
        if raw is None:
            continue
        vis = raw.copy()
        vis, boxes = draw_boxes(vis, lbl_p)
        
        header = np.zeros((45, vis.shape[1], 3), dtype=np.uint8)
        header[:] = (35, 35, 35)
        cv2.putText(header, f"Sample #{idx} [{ds}]: {img_name[:30]}...", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        status_txt = f"{desc} | {len(boxes)} BBox(es)" if boxes else f"{desc} | Clean Background"
        color = (0, 255, 0) if boxes else (0, 200, 255)
        cv2.putText(header, status_txt, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        combined = np.vstack([header, vis])
        resized = cv2.resize(combined, (target_w, target_h))
        panels.append(resized)
        
    if len(panels) == 4:
        row1 = np.hstack([panels[0], panels[1]])
        row2 = np.hstack([panels[2], panels[3]])
        grid = np.vstack([row1, row2])
        out_grid = os.path.join(art_dir, "new_datasets_verified_grid.jpg")
        cv2.imwrite(out_grid, grid)
        print(f"[✓] Saved new datasets verification grid: {out_grid}")

if __name__ == "__main__":
    main()
