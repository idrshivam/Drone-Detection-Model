#!/usr/bin/env python3
"""
Verify Multi-Class Standardized Labels:
Plots sample images for drone (0), helicopter (1), airplane (2), and bird negative background.
Saves composite grid into artifacts directory.
"""

import os
import random
import cv2
import numpy as np

CLASS_NAMES = {
    0: ("drone", (0, 255, 0)),        # Green
    1: ("helicopter", (255, 180, 0)),  # Cyan/Blue
    2: ("airplane", (0, 100, 255))     # Orange/Red
}

def draw_boxes(img, label_path):
    h, w = img.shape[:2]
    if not os.path.exists(label_path):
        return img, []
    
    with open(label_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
        
    found_classes = []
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
            
            name, color = CLASS_NAMES.get(cls_id, (f"cls_{cls_id}", (200, 200, 200)))
            found_classes.append(name)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label_text = f"{name} ({cls_id})"
            
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
            cv2.putText(img, label_text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
    return img, found_classes

def main():
    ds_path = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/DataSet1"
    train_img_dir = os.path.join(ds_path, "train", "images")
    train_lbl_dir = os.path.join(ds_path, "train", "labels")
    
    # Find 1 sample of drone (0), 1 of helicopter (1), 1 of airplane (2), and 1 negative background (empty)
    samples = {"drone": None, "helicopter": None, "airplane": None, "negative": None}
    
    for f in os.listdir(train_lbl_dir):
        if not f.endswith(".txt"):
            continue
        stem = os.path.splitext(f)[0]
        lbl_p = os.path.join(train_lbl_dir, f)
        img_p = os.path.join(train_img_dir, stem + ".jpg")
        if not os.path.exists(img_p):
            continue
            
        with open(lbl_p) as fp:
            lines = [l.strip() for l in fp if l.strip()]
            
        if not lines and samples["negative"] is None:
            samples["negative"] = (img_p, lbl_p, "Negative Sample (Bird Discarded - 0 bytes)")
        elif lines:
            classes = [int(l.split()[0]) for l in lines]
            if 0 in classes and samples["drone"] is None:
                samples["drone"] = (img_p, lbl_p, "Target: DRONE (Class 0)")
            elif 1 in classes and samples["helicopter"] is None:
                samples["helicopter"] = (img_p, lbl_p, "Target: HELICOPTER (Class 1)")
            elif 2 in classes and samples["airplane"] is None:
                samples["airplane"] = (img_p, lbl_p, "Target: AIRPLANE (Class 2)")
                
        if all(v is not None for v in samples.values()):
            break
            
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    target_w, target_h = 640, 480
    panels = []
    
    for key, (img_p, lbl_p, desc) in samples.items():
        raw = cv2.imread(img_p)
        if raw is None:
            continue
        vis = raw.copy()
        vis, classes_found = draw_boxes(vis, lbl_p)
        
        header = np.zeros((45, vis.shape[1], 3), dtype=np.uint8)
        header[:] = (35, 35, 35)
        cv2.putText(header, f"Sample: {os.path.basename(img_p)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(header, f"{desc} | Detected: {', '.join(classes_found) if classes_found else 'Clean Background'}", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        combined = np.vstack([header, vis])
        resized = cv2.resize(combined, (target_w, target_h))
        panels.append(resized)
        
    if len(panels) == 4:
        row1 = np.hstack([panels[0], panels[1]])
        row2 = np.hstack([panels[2], panels[3]])
        grid = np.vstack([row1, row2])
        grid_out = os.path.join(art_dir, "multiclass_verified_grid.jpg")
        cv2.imwrite(grid_out, grid)
        print(f"[✓] Saved multi-class grid verification: {grid_out}")

if __name__ == "__main__":
    main()
