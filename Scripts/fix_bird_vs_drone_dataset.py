#!/usr/bin/env python3
"""
Fix Bird_vs_Drone_dataset:
1. Converts polygon segmentation masks for drones (DTR, DV, DT) to normalized YOLO bboxes [0 xc yc w h].
2. Sets all bird labels (BTR, BV, BT) to empty (0-byte) files as negative background samples.
3. Enforces 3-class standard (0: drone, 1: helicopter, 2: airplane).
4. Verifies 1-to-1 image-label pairing and updates data.yaml.
"""

import os
import sys
import yaml
import glob
from collections import Counter

def clamp(val, min_val=0.0, max_val=1.0):
    return max(min_val, min(max_val, val))

def polygon_to_bbox(coords):
    xs = [float(x) for x in coords[0::2]]
    ys = [float(y) for x in coords[1::2]] # wait, bug check!
    pass

def process_drone_line(line):
    parts = line.strip().split()
    if not parts:
        return None
    
    if len(parts) == 5:
        # Standard bbox
        cls_id = 0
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
    base_dir = os.path.abspath("newDatasets/Bird_vs_Drone_dataset/Dataset")
    print(f"[*] Starting Bird_vs_Drone_dataset processing at: {base_dir}")
    
    splits = ["train", "valid", "test"]
    stats = {}
    
    for split in splits:
        img_dir = os.path.join(base_dir, split, "images")
        lbl_dir = os.path.join(base_dir, split, "labels")
        
        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            print(f"[!] Warning: Missing directories in {split}")
            continue
            
        img_files = set(os.listdir(img_dir))
        lbl_files = set(os.listdir(lbl_dir))
        
        # Match check
        img_stems = {os.path.splitext(f)[0]: f for f in img_files}
        lbl_stems = {os.path.splitext(f)[0]: f for f in lbl_files}
        
        common_stems = set(img_stems.keys()) & set(lbl_stems.keys())
        orphaned_imgs = set(img_stems.keys()) - set(lbl_stems.keys())
        orphaned_lbls = set(lbl_stems.keys()) - set(img_stems.keys())
        
        print(f"\n--- Processing Split: {split} ---")
        print(f"  Images: {len(img_files)}, Labels: {len(lbl_files)}")
        print(f"  Matching pairs: {len(common_stems)}")
        if orphaned_imgs:
            print(f"  [!] Orphaned images (no label): {len(orphaned_imgs)}")
        if orphaned_lbls:
            print(f"  [!] Orphaned labels (no image): {len(orphaned_lbls)}")
            
        drone_count = 0
        bird_count = 0
        polygon_converted = 0
        standard_kept = 0
        drone_boxes_total = 0
        
        for stem in sorted(common_stems):
            lbl_file = lbl_stems[stem]
            lbl_path = os.path.join(lbl_dir, lbl_file)
            
            is_bird = stem.startswith("BTR") or stem.startswith("BV") or stem.startswith("BT")
            is_drone = stem.startswith("DTR") or stem.startswith("DV") or stem.startswith("DT")
            
            if is_bird:
                bird_count += 1
                # Wipe label to 0 bytes (negative background sample)
                with open(lbl_path, "w") as fp:
                    fp.write("")
            elif is_drone:
                drone_count += 1
                new_lines = []
                with open(lbl_path, "r", errors="ignore") as fp:
                    raw_lines = [l.strip() for l in fp if l.strip()]
                
                for line in raw_lines:
                    parts = line.split()
                    if len(parts) > 5:
                        polygon_converted += 1
                    elif len(parts) == 5:
                        standard_kept += 1
                    
                    bbox_line = process_drone_line(line)
                    if bbox_line:
                        new_lines.append(bbox_line)
                
                drone_boxes_total += len(new_lines)
                with open(lbl_path, "w") as fp:
                    if new_lines:
                        fp.write("\n".join(new_lines) + "\n")
                    else:
                        fp.write("")
            else:
                print(f"  [?] Unknown prefix for file: {lbl_file}")
                
        stats[split] = {
            "total_pairs": len(common_stems),
            "drone_images": drone_count,
            "bird_images": bird_count,
            "polygon_converted": polygon_converted,
            "standard_kept": standard_kept,
            "drone_boxes_total": drone_boxes_total
        }
        print(f"  Split summary: {drone_count} Drone images ({drone_boxes_total} bboxes, {polygon_converted} polygons converted), {bird_count} Bird negative images")

    # Update data.yaml files
    yaml_paths = [
        os.path.abspath("newDatasets/Bird_vs_Drone_dataset/data.yaml"),
        os.path.abspath("newDatasets/Bird_vs_Drone_dataset/Dataset/data.yaml")
    ]
    
    yaml_content = f"""# Bird_vs_Drone_dataset — Cleaned & Standardized
# Bounding box polygons converted to normalized [cls xc yc w h]
# Bird images set to 0-byte negative background samples
path: {base_dir}
train: train/images
val: valid/images
test: test/images

nc: 3

names:
  0: drone
  1: helicopter
  2: airplane
"""
    for yp in yaml_paths:
        with open(yp, "w") as f:
            f.write(yaml_content)
        print(f"[✓] Updated: {yp}")

    print("\n================ FINAL SUMMARY ================")
    for split, s in stats.items():
        print(f"Split {split.upper()}: {s['total_pairs']} pairs | {s['drone_images']} Drones ({s['drone_boxes_total']} boxes) | {s['bird_images']} Bird Negatives")
    print("===============================================")

if __name__ == "__main__":
    main()
