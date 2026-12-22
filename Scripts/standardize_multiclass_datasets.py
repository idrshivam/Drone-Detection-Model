#!/usr/bin/env python3
"""
Standardize Multi-Class Datasets:
Remaps class indices in DataSet1, DroneImages-YOLO26, and Drones Detection.v6i.yolo26
to the canonical 3-class standard:
  0: drone
  1: helicopter
  2: airplane
  (bird annotations are removed / converted to 0-byte negative backgrounds).
"""

import os
import glob
import yaml

CLASS_MAPPING_ROBOFLOW_4CLS = {
    "0": "2",  # airplane -> 2
    "1": None, # bird -> drop (negative background)
    "2": "0",  # drone -> 0
    "3": "1",  # helicopter -> 1
}

def standardize_dataset(ds_path, ds_name, mapping):
    print(f"\n==========================================")
    print(f"[*] Processing: {ds_name} at {ds_path}")
    print(f"==========================================")
    
    splits = ["train", "valid", "test"]
    total_reannotated = 0
    total_birds_dropped = 0
    total_boxes_kept = 0
    total_empty_labels = 0
    
    for split in splits:
        # Check possible directory structures
        lbl_dir = os.path.join(ds_path, split, "labels")
        img_dir = os.path.join(ds_path, split, "images")
        
        if not os.path.exists(lbl_dir):
            lbl_dir = os.path.join(ds_path, "labels", split)
            img_dir = os.path.join(ds_path, "images", split)
            
        if not os.path.exists(lbl_dir):
            continue
            
        lbl_files = [f for f in os.listdir(lbl_dir) if f.endswith(".txt")]
        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.exists(img_dir) else []
        
        split_birds = 0
        split_kept = 0
        split_empty = 0
        
        for f in lbl_files:
            p = os.path.join(lbl_dir, f)
            with open(p, "r", errors="ignore") as fp:
                lines = [l.strip() for l in fp if l.strip()]
                
            new_lines = []
            for line in lines:
                parts = line.split()
                if not parts:
                    continue
                orig_cls = parts[0]
                if orig_cls in mapping:
                    target_cls = mapping[orig_cls]
                    if target_cls is None:
                        split_birds += 1
                    else:
                        new_lines.append(f"{target_cls} {' '.join(parts[1:])}")
                        split_kept += 1
                else:
                    # Unknown class, keep as drone 0 by default
                    new_lines.append(f"0 {' '.join(parts[1:])}")
                    split_kept += 1
                    
            with open(p, "w") as fp:
                if new_lines:
                    fp.write("\n".join(new_lines) + "\n")
                else:
                    split_empty += 1
                    fp.write("")
                    
        total_birds_dropped += split_birds
        total_boxes_kept += split_kept
        total_empty_labels += split_empty
        total_reannotated += len(lbl_files)
        print(f"  Split {split}: {len(lbl_files)} labels ({len(img_files)} images) | Kept boxes: {split_kept} | Bird boxes dropped: {split_birds} | Empty background files: {split_empty}")

    # Update data.yaml
    yaml_paths = glob.glob(os.path.join(ds_path, "**", "data.yaml"), recursive=True) + glob.glob(os.path.join(ds_path, "data.yaml"))
    yaml_paths = list(set(yaml_paths))
    
    yaml_text = f"""# {ds_name} — Standardized 3-Class Configuration
path: {os.path.abspath(ds_path)}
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
            f.write(yaml_text)
        print(f"  [✓] Updated config: {yp}")
        
    print(f"Summary for {ds_name}: {total_reannotated} files processed | {total_boxes_kept} target boxes kept | {total_birds_dropped} bird boxes dropped | {total_empty_labels} negative background files")

def main():
    base = os.path.abspath("newDatasets")
    
    # 1. DataSet1
    ds1_path = os.path.join(base, "DataSet1")
    if os.path.exists(ds1_path):
        standardize_dataset(ds1_path, "DataSet1", CLASS_MAPPING_ROBOFLOW_4CLS)
        
    # 2. DroneImages-YOLO26
    ds_di_path = os.path.join(base, "DroneImages-YOLO26")
    if os.path.exists(ds_di_path):
        standardize_dataset(ds_di_path, "DroneImages-YOLO26", CLASS_MAPPING_ROBOFLOW_4CLS)
        
    # 3. Drones Detection.v6i.yolo26
    ds_dd_path = os.path.join(base, "Drones Detection.v6i.yolo26")
    if os.path.exists(ds_dd_path):
        standardize_dataset(ds_dd_path, "Drones Detection.v6i.yolo26", CLASS_MAPPING_ROBOFLOW_4CLS)

    # 4. DataSet2-A (Already 1-class drone, just standardize data.yaml)
    ds2a_path = os.path.join(base, "DataSet2-A")
    if os.path.exists(ds2a_path):
        yp = os.path.join(ds2a_path, "data.yaml")
        yaml_text = f"""# DataSet2-A — Standardized 3-Class Configuration
path: {os.path.abspath(ds2a_path)}
train: images/train
val: images/test

nc: 3

names:
  0: drone
  1: helicopter
  2: airplane
"""
        with open(yp, "w") as f:
            f.write(yaml_text)
        print(f"\n[✓] Updated DataSet2-A config: {yp}")

if __name__ == "__main__":
    main()
