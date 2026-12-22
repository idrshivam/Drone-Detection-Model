#!/usr/bin/env python3
"""
Clean and Standardize UAVDB_clean dataset:
1. Converts polygon segmentation masks to normalized YOLO bounding boxes [0 xc yc w h].
2. Quarantines orphaned images (images without labels) and orphaned labels (labels without images).
3. Ensures 100% 1-to-1 matching parity between images and labels.
4. Enforces 3-class standard (0: drone, 1: helicopter, 2: airplane) in data.yaml.
"""

import os
import shutil
import glob
import cv2
import numpy as np

def clamp(val, min_val=0.0, max_val=1.0):
    return max(min_val, min(max_val, val))

def process_polygon_line(line):
    parts = line.strip().split()
    if not parts:
        return None
    
    if len(parts) == 5:
        # Standard bbox
        try:
            xc = clamp(float(parts[1]))
            yc = clamp(float(parts[2]))
            w = clamp(float(parts[3]))
            h = clamp(float(parts[4]))
            if w > 0.001 and h > 0.001:
                return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        except ValueError:
            return None
    elif len(parts) > 5:
        # Polygon segmentation
        try:
            pts = [float(x) for x in parts[1:]]
            if len(pts) < 4:
                return None
            xs = pts[0::2]
            ys = pts[1::2]
            if not xs or not ys:
                return None
            min_x = clamp(min(xs))
            max_x = clamp(max(xs))
            min_y = clamp(min(ys))
            max_y = clamp(max(ys))
            
            w = max_x - min_x
            h = max_y - min_y
            xc = min_x + (w / 2.0)
            yc = min_y + (h / 2.0)
            
            if w > 0.001 and h > 0.001:
                return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        except ValueError:
            return None
    return None

def main():
    base_dir = os.path.abspath("newDatasets/UAVDB_clean")
    quarantine_dir = os.path.join(base_dir, "quarantine")
    os.makedirs(quarantine_dir, exist_ok=True)
    
    print(f"[*] Starting UAVDB_clean processing at: {base_dir}")
    print(f"[*] Quarantining orphaned files to: {quarantine_dir}")
    
    stats = {}
    
    for split in ["train", "val"]:
        img_dir = os.path.join(base_dir, "images", split)
        lbl_dir = os.path.join(base_dir, "labels", split)
        
        q_img_dir = os.path.join(quarantine_dir, "images", split)
        q_lbl_dir = os.path.join(quarantine_dir, "labels", split)
        os.makedirs(q_img_dir, exist_ok=True)
        os.makedirs(q_lbl_dir, exist_ok=True)
        
        img_files = {f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))}
        lbl_files = {f for f in os.listdir(lbl_dir) if f.endswith('.txt')}
        
        img_stems = {os.path.splitext(f)[0]: f for f in img_files}
        lbl_stems = {os.path.splitext(f)[0]: f for f in lbl_files}
        
        common_stems = set(img_stems.keys()) & set(lbl_stems.keys())
        orphaned_imgs = set(img_stems.keys()) - set(lbl_stems.keys())
        orphaned_lbls = set(lbl_stems.keys()) - set(img_stems.keys())
        
        print(f"\n--- Split: {split} ---")
        print(f"  Initial Images: {len(img_files)}, Initial Labels: {len(lbl_files)}")
        print(f"  Valid Pairs: {len(common_stems)}")
        print(f"  Moving {len(orphaned_imgs)} orphaned images to quarantine...")
        for stem in orphaned_imgs:
            src = os.path.join(img_dir, img_stems[stem])
            dst = os.path.join(q_img_dir, img_stems[stem])
            shutil.move(src, dst)
            
        print(f"  Moving {len(orphaned_lbls)} orphaned labels to quarantine...")
        for stem in orphaned_lbls:
            src = os.path.join(lbl_dir, lbl_stems[stem])
            dst = os.path.join(q_lbl_dir, lbl_stems[stem])
            shutil.move(src, dst)
            
        # Process valid label files
        converted_polygons = 0
        total_boxes = 0
        
        for stem in common_stems:
            lbl_file = lbl_stems[stem]
            lbl_path = os.path.join(lbl_dir, lbl_file)
            
            with open(lbl_path, "r", errors="ignore") as fp:
                raw_lines = [l.strip() for l in fp if l.strip()]
                
            new_lines = []
            for line in raw_lines:
                bbox_line = process_polygon_line(line)
                if bbox_line:
                    new_lines.append(bbox_line)
                    if len(line.split()) > 5:
                        converted_polygons += 1
                        
            total_boxes += len(new_lines)
            with open(lbl_path, "w") as fp:
                if new_lines:
                    fp.write("\n".join(new_lines) + "\n")
                else:
                    fp.write("")
                    
        # Remove any lingering cache files
        cache_files = glob.glob(os.path.join(base_dir, "labels", "*.cache")) + glob.glob(os.path.join(lbl_dir, "*.cache"))
        for cf in cache_files:
            if os.path.exists(cf):
                os.remove(cf)
                
        stats[split] = {
            "valid_pairs": len(common_stems),
            "quarantined_images": len(orphaned_imgs),
            "quarantined_labels": len(orphaned_lbls),
            "polygons_converted": converted_polygons,
            "total_boxes": total_boxes
        }
        print(f"  Cleaned {split}: {len(common_stems)} pairs, {total_boxes} boxes ({converted_polygons} polygons converted)")
        
    # Update data.yaml
    yaml_path = os.path.join(base_dir, "data.yaml")
    yaml_content = f"""# UAVDB_clean — Cleaned & Standardized
# Polygons converted to normalized [cls xc yc w h]
# Orphaned unlabelled images/labels quarantined
path: {base_dir}
train: images/train
val: images/val

nc: 3

names:
  0: drone
  1: helicopter
  2: airplane
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\n[✓] Updated {yaml_path}")
    
    print("\n================ FINAL UAVDB SUMMARY ================")
    for split, s in stats.items():
        print(f"Split {split.upper()}: {s['valid_pairs']} valid pairs | {s['total_boxes']} boxes | {s['quarantined_images']} quarantined imgs | {s['quarantined_labels']} quarantined lbls")
    print("=====================================================")

if __name__ == "__main__":
    main()
