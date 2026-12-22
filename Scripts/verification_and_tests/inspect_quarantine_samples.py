#!/usr/bin/env python3
"""
Inspect quarantined unannotated images from UAVDB_clean:
Samples random images from train/val quarantine and builds a visual inspection grid
to check if they contain drones or are pure background frames.
"""

import os
import random
import cv2
import numpy as np

def main():
    base_q = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/UAVDB_clean/quarantine/images"
    train_q = os.path.join(base_q, "train")
    val_q = os.path.join(base_q, "val")
    
    train_files = [os.path.join(train_q, f) for f in os.listdir(train_q) if f.lower().endswith(('.jpg', '.jpeg', '.png'))] if os.path.exists(train_q) else []
    val_files = [os.path.join(val_q, f) for f in os.listdir(val_q) if f.lower().endswith(('.jpg', '.jpeg', '.png'))] if os.path.exists(val_q) else []
    
    print(f"Total quarantined images: {len(train_files)} (train) + {len(val_files)} (val)")
    
    random.seed(42)
    # Pick 6 from train and 2 from val
    sampled_train = random.sample(train_files, min(6, len(train_files)))
    sampled_val = random.sample(val_files, min(2, len(val_files)))
    all_sampled = sampled_train + sampled_val
    
    art_dir = "/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe"
    os.makedirs(art_dir, exist_ok=True)
    
    target_w, target_h = 640, 480
    panels = []
    
    for idx, img_path in enumerate(all_sampled, 1):
        raw = cv2.imread(img_path)
        if raw is None:
            continue
        vis = raw.copy()
        
        split_name = "TRAIN" if "train" in img_path else "VAL"
        header = np.zeros((45, vis.shape[1], 3), dtype=np.uint8)
        header[:] = (30, 30, 30)
        cv2.putText(header, f"Sample #{idx} [{split_name}]: {os.path.basename(img_path)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(header, "UNANNOTATED QUARANTINE SAMPLE (Visual Inspection)", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        
        combined = np.vstack([header, vis])
        resized = cv2.resize(combined, (target_w, target_h))
        panels.append(resized)
        
        # Save individual
        out_single = os.path.join(art_dir, f"quarantine_sample_{idx}.jpg")
        cv2.imwrite(out_single, resized)
        print(f"[✓] Saved individual sample: {out_single}")

    # Build 2x4 or 2x2 grid
    if len(panels) >= 4:
        row1 = np.hstack(panels[:2])
        row2 = np.hstack(panels[2:4])
        grid = np.vstack([row1, row2])
        grid_out = os.path.join(art_dir, "uavdb_quarantine_inspection_grid1.jpg")
        cv2.imwrite(grid_out, grid)
        print(f"[✓] Saved grid 1: {grid_out}")
        
    if len(panels) >= 8:
        row3 = np.hstack(panels[4:6])
        row4 = np.hstack(panels[6:8])
        grid2 = np.vstack([row3, row4])
        grid_out2 = os.path.join(art_dir, "uavdb_quarantine_inspection_grid2.jpg")
        cv2.imwrite(grid_out2, grid2)
        print(f"[✓] Saved grid 2: {grid_out2}")

if __name__ == "__main__":
    main()
