#!/usr/bin/env python3
"""
Visual verification for extracted Drone-detection-dataset-master:
Plots bounding boxes directly from the extracted YOLO images and labels
across Drone (0), Helicopter (1), Airplane (2), and Bird Negative (0 bytes).
Saves composite grid into the brain artifacts directory.
"""

import os
import random
import cv2
import numpy as np

CLASS_CONFIG = {
    0: ("drone", (0, 255, 0)),        # Green
    1: ("helicopter", (255, 180, 0)),  # Cyan
    2: ("airplane", (0, 100, 255))     # Orange
}

def draw_boxes(img, lbl_path):
    h, w = img.shape[:2]
    if not os.path.exists(lbl_path):
        return img, []
        
    with open(lbl_path) as f:
        lines = [l.strip() for l in f if l.strip()]
        
    boxes = []
    for l in lines:
        parts = l.split()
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
            
            name, color = CLASS_CONFIG.get(cls_id, (f"cls_{cls_id}", (255, 255, 255)))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            tag = f"{name} ({cls_id})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
            cv2.putText(img, tag, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            boxes.append((cls_id, name))
            
    return img, boxes

def main():
    base = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/Drone-detection-dataset-master/extracted_yolo_dataset"
    img_dir = os.path.join(base, "images/train")
    lbl_dir = os.path.join(base, "labels/train")
    
    # Select 1 visible drone, 1 thermal drone, 1 helicopter, 1 airplane
    samples = {
        "V_DRONE": None,
        "IR_DRONE": None,
        "HELICOPTER": None,
        "AIRPLANE": None
    }
    
    # Find sample files
    all_imgs = os.listdir(img_dir)
    random.seed(99)
    random.shuffle(all_imgs)
    
    for f in all_imgs:
        stem = os.path.splitext(f)[0]
        lbl_p = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lbl_p):
            continue
            
        with open(lbl_p) as fp:
            lines = [l.strip() for l in fp if l.strip()]
            
        if lines:
            cls_id = int(lines[0].split()[0])
            if f.startswith("V_DRONE") and cls_id == 0 and samples["V_DRONE"] is None:
                samples["V_DRONE"] = (f, "Visible Drone (Class 0)")
            elif f.startswith("IR_DRONE") and cls_id == 0 and samples["IR_DRONE"] is None:
                samples["IR_DRONE"] = (f, "Thermal IR Drone (Class 0)")
            elif "HELICOPTER" in f and cls_id == 1 and samples["HELICOPTER"] is None:
                samples["HELICOPTER"] = (f, "Helicopter (Class 1)")
            elif "AIRPLANE" in f and cls_id == 2 and samples["AIRPLANE"] is None:
                samples["AIRPLANE"] = (f, "Airplane (Class 2)")
                
        if all(v is not None for v in samples.values()):
            break
            
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    target_w, target_h = 640, 480
    panels = []
    
    for key, val in samples.items():
        if val is None:
            continue
        fname, desc = val
        img_p = os.path.join(img_dir, fname)
        lbl_p = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
        
        raw = cv2.imread(img_p)
        if raw is None:
            continue
        vis = raw.copy()
        vis, boxes = draw_boxes(vis, lbl_p)
        
        header = np.zeros((45, vis.shape[1], 3), dtype=np.uint8)
        header[:] = (35, 35, 35)
        cv2.putText(header, f"Extracted: {fname}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        status_txt = f"{desc} | {len(boxes)} Box(es)" if boxes else f"{desc} | Clean Background"
        cv2.putText(header, status_txt, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        combined = np.vstack([header, vis])
        resized = cv2.resize(combined, (target_w, target_h))
        panels.append(resized)
        
    if len(panels) == 4:
        row1 = np.hstack([panels[0], panels[1]])
        row2 = np.hstack([panels[2], panels[3]])
        grid = np.vstack([row1, row2])
        out_p = os.path.join(art_dir, "extracted_master_verified_grid.jpg")
        cv2.imwrite(out_p, grid)
        print(f"[✓] Saved extracted master grid verification: {out_p}")

if __name__ == "__main__":
    main()
