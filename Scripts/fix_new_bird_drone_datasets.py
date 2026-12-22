#!/usr/bin/env python3
"""
Standardize newly added bird-vs-drone datasets:
1. drone-vs-bird.v1i.yolo26
2. DroneVSbirds-YOLO26
3. DroneVSbirds2-YOLO26

Mapping:
  Class 0 (Bird) -> Dropped (0-byte negative background sample)
  Class 1 (Drone/Object) -> Remapped to Class 0 (drone)
Updates data.yaml to canonical 3-class scheme.
"""

import os
import glob
import yaml

TARGETS = [
    ("drone-vs-bird.v1i.yolo26", {"0": None, "1": "0"}),
    ("DroneVSbirds-YOLO26", {"0": None, "1": "0"}),
    ("DroneVSbirds2-YOLO26", {"0": None, "1": "0"})
]

def process_dataset(ds_name, mapping):
    base_dir = os.path.abspath(os.path.join("newDatasets", ds_name))
    print(f"\n=======================================================")
    print(f"[*] Standardizing: {ds_name} at {base_dir}")
    print(f"=======================================================")
    
    splits = ["train", "valid", "test"]
    stats = {}
    
    for split in splits:
        lbl_dir = os.path.join(base_dir, split, "labels")
        img_dir = os.path.join(base_dir, split, "images")
        
        if not os.path.exists(lbl_dir):
            continue
            
        lbl_files = [f for f in os.listdir(lbl_dir) if f.endswith(".txt")]
        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.exists(img_dir) else []
        
        drones_kept = 0
        birds_dropped = 0
        empty_labels = 0
        
        for f in lbl_files:
            lbl_path = os.path.join(lbl_dir, f)
            with open(lbl_path, "r", errors="ignore") as fp:
                lines = [l.strip() for l in fp if l.strip()]
                
            new_lines = []
            for line in lines:
                parts = line.split()
                if not parts:
                    continue
                orig_cls = parts[0]
                target_cls = mapping.get(orig_cls, "0")
                if target_cls is None:
                    birds_dropped += 1
                else:
                    new_lines.append(f"{target_cls} {' '.join(parts[1:])}")
                    drones_kept += 1
                    
            with open(lbl_path, "w") as fp:
                if new_lines:
                    fp.write("\n".join(new_lines) + "\n")
                else:
                    empty_labels += 1
                    fp.write("")
                    
        stats[split] = {
            "total_files": len(lbl_files),
            "drones_kept": drones_kept,
            "birds_dropped": birds_dropped,
            "empty_labels": empty_labels
        }
        print(f"  Split {split}: {len(lbl_files)} files | Drone boxes: {drones_kept} | Bird boxes dropped: {birds_dropped} | Clean background files: {empty_labels}")
        
    # Update data.yaml
    yaml_paths = glob.glob(os.path.join(base_dir, "**", "data.yaml"), recursive=True) + glob.glob(os.path.join(base_dir, "data.yaml"))
    yaml_paths = list(set(yaml_paths))
    
    yaml_content = f"""# {ds_name} — Standardized 3-Class Configuration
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
        print(f"  [✓] Updated {yp}")

def main():
    for ds_name, mapping in TARGETS:
        process_dataset(ds_name, mapping)
    print("\n[✓] All new datasets successfully standardized!")

if __name__ == "__main__":
    main()
