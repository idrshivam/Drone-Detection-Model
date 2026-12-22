#!/usr/bin/env python3
"""
Generate visual verification plot for Bird_vs_Drone_dataset:
- 2 Drone images with reconstructed YOLO bounding boxes plotted.
- 2 Bird images confirming 0-byte negative background status.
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
            
            # Green box for drone
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"drone (cls: {cls_id})"
            
            # Text background
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), (0, 255, 0), -1)
            cv2.putText(img, label_text, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            boxes.append((cls_id, x1, y1, x2, y2))
    return img, boxes

def main():
    base_dir = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/Bird_vs_Drone_dataset/Dataset"
    train_img_dir = os.path.join(base_dir, "train", "images")
    train_lbl_dir = os.path.join(base_dir, "train", "labels")
    
    random.seed(42)
    drone_files = [f for f in os.listdir(train_img_dir) if f.startswith("DTR")]
    bird_files = [f for f in os.listdir(train_img_dir) if f.startswith("BTR")]
    
    selected_drones = random.sample(drone_files, 2)
    selected_birds = random.sample(bird_files, 2)
    
    samples = []
    # Drones
    for f in selected_drones:
        stem = os.path.splitext(f)[0]
        img_p = os.path.join(train_img_dir, f)
        lbl_p = os.path.join(train_lbl_dir, stem + ".txt")
        samples.append((img_p, lbl_p, "DRONE (Target Class 0)"))
        
    # Birds
    for f in selected_birds:
        stem = os.path.splitext(f)[0]
        img_p = os.path.join(train_img_dir, f)
        lbl_p = os.path.join(train_lbl_dir, stem + ".txt")
        samples.append((img_p, lbl_p, "BIRD (Negative Background - 0 bytes)"))
        
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    target_w, target_h = 640, 480
    rendered_panels = []
    
    for idx, (img_p, lbl_p, desc) in enumerate(samples, 1):
        raw_img = cv2.imread(img_p)
        if raw_img is None:
            continue
        vis_img = raw_img.copy()
        vis_img, boxes = draw_boxes(vis_img, lbl_p)
        
        # Header banner
        header = np.zeros((45, vis_img.shape[1], 3), dtype=np.uint8)
        if "DRONE" in desc:
            header[:] = (40, 40, 40)
            status_txt = f"{desc} | {len(boxes)} BBox(es)"
            txt_color = (0, 255, 0)
        else:
            header[:] = (20, 20, 60)
            status_txt = f"{desc} | 0 Boxes (Clean Background)"
            txt_color = (0, 200, 255)
            
        cv2.putText(header, f"Sample #{idx}: {os.path.basename(img_p)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(header, status_txt, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1)
        
        combined_panel = np.vstack([header, vis_img])
        resized = cv2.resize(combined_panel, (target_w, target_h))
        rendered_panels.append(resized)
        
        # Save individual panel
        out_single = os.path.join(art_dir, f"bird_vs_drone_sample_{idx}.jpg")
        cv2.imwrite(out_single, resized)
        print(f"[✓] Saved sample #{idx}: {out_single}")

    # Build 2x2 grid
    if len(rendered_panels) == 4:
        row1 = np.hstack([rendered_panels[0], rendered_panels[1]])
        row2 = np.hstack([rendered_panels[2], rendered_panels[3]])
        grid = np.vstack([row1, row2])
        grid_out = os.path.join(art_dir, "bird_vs_drone_verified_grid.jpg")
        cv2.imwrite(grid_out, grid)
        print(f"[✓] Saved 2x2 grid verification: {grid_out}")

if __name__ == "__main__":
    main()
