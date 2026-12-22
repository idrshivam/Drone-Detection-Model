#!/usr/bin/env python3
"""
Generate visual verification plot for UAVDB_clean:
- 4 random samples with reconstructed bounding boxes plotted.
Saves composite grid into the brain artifacts directory.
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
            label_text = f"drone (cls: {cls_id})"
            
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), (0, 255, 0), -1)
            cv2.putText(img, label_text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            boxes.append((cls_id, x1, y1, x2, y2))
    return img, boxes

def main():
    base_dir = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/UAVDB_clean"
    train_img_dir = os.path.join(base_dir, "images", "train")
    train_lbl_dir = os.path.join(base_dir, "labels", "train")
    
    random.seed(123)
    img_files = sorted(os.listdir(train_img_dir))
    selected = random.sample(img_files, 4)
    
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    target_w, target_h = 640, 480
    rendered_panels = []
    
    for idx, f in enumerate(selected, 1):
        stem = os.path.splitext(f)[0]
        img_p = os.path.join(train_img_dir, f)
        lbl_p = os.path.join(train_lbl_dir, stem + ".txt")
        
        raw_img = cv2.imread(img_p)
        if raw_img is None:
            continue
        vis_img = raw_img.copy()
        vis_img, boxes = draw_boxes(vis_img, lbl_p)
        
        header = np.zeros((45, vis_img.shape[1], 3), dtype=np.uint8)
        header[:] = (40, 40, 40)
        cv2.putText(header, f"UAVDB Sample #{idx}: {f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(header, f"DRONE (Class 0) | {len(boxes)} BBox(es) Converted from Polygon", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        combined = np.vstack([header, vis_img])
        resized = cv2.resize(combined, (target_w, target_h))
        rendered_panels.append(resized)
        
    if len(rendered_panels) == 4:
        row1 = np.hstack([rendered_panels[0], rendered_panels[1]])
        row2 = np.hstack([rendered_panels[2], rendered_panels[3]])
        grid = np.vstack([row1, row2])
        grid_out = os.path.join(art_dir, "uavdb_verified_grid.jpg")
        cv2.imwrite(grid_out, grid)
        print(f"[✓] Saved UAVDB grid verification: {grid_out}")

if __name__ == "__main__":
    main()
