#!/usr/bin/env python3
"""
Production Frame Extraction & Dataset Splitter for Drone-detection-dataset-master:
- Extracts full-native (1:1) frames from 650 surveillance videos (Visible RGB & Thermal IR).
- Performs Sequence-Level Stratified Splitting (70% Train, 15% Val, 15% Test) with ZERO data leakage.
- Decodes MATLAB groundTruth MCOS objects via mcos-decoder.
- Maps classes to project canonical 3-class standard:
    0: drone
    1: helicopter
    2: airplane
    (bird images are converted to 0-byte negative background samples).
- Fully resume-safe (skips already extracted frames) with JPEG optimization.
"""

import os
import sys
import argparse
import random
import cv2
import yaml
from collections import defaultdict
from mcos_decoder import load_groundtruth

CLASS_MAPPING = {
    "DRONE": 0,
    "HELICOPTER": 1,
    "AIRPLANE": 2,
    "BIRD": None  # Negative background sample
}

def clamp(val, min_val=0.0001, max_val=0.9999):
    return max(min_val, min(max_val, val))

def get_video_sequences(base_data_dir):
    """
    Catalog all video sequences and group them by (stream, category).
    stream: Video_IR or Video_V
    category: DRONE, HELICOPTER, AIRPLANE, BIRD
    """
    groups = defaultdict(list)
    
    for stream in ["Video_IR", "Video_V"]:
        stream_path = os.path.join(base_data_dir, stream)
        if not os.path.exists(stream_path):
            continue
            
        mat_files = sorted([f for f in os.listdir(stream_path) if f.endswith("_LABELS.mat")])
        for mat_f in mat_files:
            prefix = mat_f.replace("_LABELS.mat", "")
            mp4_f = f"{prefix}.mp4"
            mp4_path = os.path.join(stream_path, mp4_f)
            mat_path = os.path.join(stream_path, mat_f)
            
            if not os.path.exists(mp4_path):
                print(f"[!] Warning: Missing mp4 for {mat_f}")
                continue
                
            parts = prefix.split("_")
            if len(parts) >= 2:
                category = parts[1].upper()
            else:
                category = "UNKNOWN"
                
            groups[(stream, category)].append({
                "prefix": prefix,
                "stream": stream,
                "category": category,
                "mp4_path": mp4_path,
                "mat_path": mat_path
            })
            
    return groups

def partition_sequences(groups, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Perform sequence-level stratified splitting across all (stream, category) buckets.
    Ensures 0 data leakage across train, val, and test splits.
    """
    random.seed(seed)
    split_assignments = {"train": [], "val": [], "test": []}
    
    for (stream, cat), seq_list in sorted(groups.items()):
        shuffled = seq_list.copy()
        random.shuffle(shuffled)
        
        n_total = len(shuffled)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        n_test = n_total - n_train - n_val
        
        # Boundary adjustment
        if n_test < 1 and n_total >= 3:
            n_test = 1
            n_train = n_total - n_val - n_test
            
        train_seqs = shuffled[:n_train]
        val_seqs = shuffled[n_train:n_train + n_val]
        test_seqs = shuffled[n_train + n_val:]
        
        split_assignments["train"].extend(train_seqs)
        split_assignments["val"].extend(val_seqs)
        split_assignments["test"].extend(test_seqs)
        
    return split_assignments

def extract_sequence(seq_info, split_img_dir, split_lbl_dir, step=1, jpeg_quality=95):
    """
    Extract frames from a single video sequence and write normalized YOLO labels.
    Resume-safe: skips already extracted frames.
    """
    prefix = seq_info["prefix"]
    category = seq_info["category"]
    mp4_path = seq_info["mp4_path"]
    mat_path = seq_info["mat_path"]
    
    cls_id = CLASS_MAPPING.get(category, None)
    
    try:
        bboxes = load_groundtruth(mat_path)
    except Exception as e:
        print(f"[!] Error loading MATLAB labels for {prefix}: {e}")
        return 0, 0, 0
        
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        print(f"[!] Failed to open video: {mp4_path}")
        return 0, 0, 0
        
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    extracted_frames = 0
    box_annotations = 0
    empty_annotations = 0
    
    current_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_idx % step == 0:
            frame_stem = f"{prefix}_{current_idx:06d}"
            out_img = os.path.join(split_img_dir, f"{frame_stem}.jpg")
            out_lbl = os.path.join(split_lbl_dir, f"{frame_stem}.txt")
            
            # Resume check: skip only if both image and label exist and image is not 0 bytes
            frame_exists = (
                os.path.exists(out_img) and 
                os.path.exists(out_lbl) and 
                os.path.getsize(out_img) > 0
            )
            
            # Get bounding box for this frame
            bbox = bboxes[current_idx] if current_idx < len(bboxes) else None
            
            label_line = None
            if bbox is not None and cls_id is not None:
                x, y, w, h = bbox
                if w > 1.0 and h > 1.0 and img_w > 0 and img_h > 0:
                    xc = clamp((x + w / 2.0) / img_w)
                    yc = clamp((y + h / 2.0) / img_h)
                    nw = clamp(w / img_w)
                    nh = clamp(h / img_h)
                    label_line = f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"
                    
            if not frame_exists:
                # Write image
                cv2.imwrite(out_img, frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                # Write label
                with open(out_lbl, "w") as fp:
                    if label_line:
                        fp.write(label_line + "\n")
                    else:
                        fp.write("")
                        
            extracted_frames += 1
            if label_line:
                box_annotations += 1
            else:
                empty_annotations += 1
                
        current_idx += 1
        
    cap.release()
    return extracted_frames, box_annotations, empty_annotations

def main():
    parser = argparse.ArgumentParser(description="Extract and split Drone-detection-dataset-master into YOLO format.")
    parser.add_argument("--step", type=int, default=1, help="Frame decimation step (default 1 = extract all frames)")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and sequence split statistics without extracting frames")
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir) if os.path.basename(script_dir).lower() == "scripts" else os.path.abspath(".")
    
    candidate_dirs = [
        os.path.join(project_root, "newDatasets/Drone-detection-dataset-master"),
        os.path.abspath("newDatasets/Drone-detection-dataset-master"),
        os.path.abspath("../newDatasets/Drone-detection-dataset-master")
    ]
    base_dir = next((d for d in candidate_dirs if os.path.exists(d)), candidate_dirs[0])
    data_dir = os.path.join(base_dir, "Data")
    out_dataset_dir = os.path.join(base_dir, "extracted_yolo_dataset")
    
    print("=================================================================")
    print(" Drone-detection-dataset-master — Frame Extraction & Splitter")
    print("=================================================================")
    print(f"Source Data: {data_dir}")
    print(f"Output Path: {out_dataset_dir}")
    print(f"Frame Decimation Step: {args.step} (1 = 1:1 full extraction)")
    
    groups = get_video_sequences(data_dir)
    total_videos = sum(len(seqs) for seqs in groups.values())
    print(f"Found {total_videos} video sequences across {len(groups)} categories/modalities.\n")
    
    split_assignments = partition_sequences(groups, train_ratio=0.70, val_ratio=0.15, seed=42)
    
    print("--- Sequence-Level Split Breakdown (No Data Leakage) ---")
    for split_name in ["train", "val", "test"]:
        seqs = split_assignments[split_name]
        cat_counts = defaultdict(int)
        for s in seqs:
            cat_counts[f"{s['stream']}_{s['category']}"] += 1
        print(f"Split {split_name.upper():<5}: {len(seqs):>3} videos | Categories: {dict(cat_counts)}")
    print("--------------------------------------------------------\n")
    
    if args.dry_run:
        print("[*] Dry run mode enabled. No files were written.")
        return
        
    # Create output directory structure
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(out_dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dataset_dir, "labels", split), exist_ok=True)
        
    total_extracted_global = 0
    total_boxes_global = 0
    total_negatives_global = 0
    
    for split in ["train", "val", "test"]:
        split_img_dir = os.path.join(out_dataset_dir, "images", split)
        split_lbl_dir = os.path.join(out_dataset_dir, "labels", split)
        seqs = split_assignments[split]
        
        print(f"\n[*] Processing Split: {split.upper()} ({len(seqs)} videos)...")
        split_frames = 0
        split_boxes = 0
        split_negatives = 0
        
        for idx, seq in enumerate(seqs, 1):
            n_frames, n_boxes, n_neg = extract_sequence(
                seq, split_img_dir, split_lbl_dir, step=args.step, jpeg_quality=95
            )
            split_frames += n_frames
            split_boxes += n_boxes
            split_negatives += n_neg
            
            if idx % 10 == 0 or idx == len(seqs):
                print(f"  [{idx:>3}/{len(seqs):>3}] Progress: {split_frames:,} frames extracted so far ({split_boxes:,} bboxes, {split_negatives:,} negatives)", flush=True)
                
        print(f"[✓] Completed Split {split.upper()}: {split_frames:,} total frames ({split_boxes:,} target bboxes, {split_negatives:,} negative background frames)", flush=True)
        total_extracted_global += split_frames
        total_boxes_global += split_boxes
        total_negatives_global += split_negatives

    # Write data.yaml
    yaml_path = os.path.join(out_dataset_dir, "data.yaml")
    yaml_content = f"""# Drone-detection-dataset-master (Visible & Thermal IR Benchmark)
# Extracted from 650 video sequences with sequence-level stratified splitting (70% train / 15% val / 15% test)
path: {out_dataset_dir}
train: images/train
val: images/val
test: images/test

nc: 3

names:
  0: drone
  1: helicopter
  2: airplane
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\n[✓] Generated dataset configuration: {yaml_path}")
    
    print("\n======================= EXTRACTION SUMMARY =======================")
    print(f"Total Videos Processed : {total_videos}")
    print(f"Total Frames Extracted : {total_extracted_global:,}")
    print(f"Target Bounding Boxes  : {total_boxes_global:,} (Drone=0, Helicopter=1, Airplane=2)")
    print(f"Negative Backgrounds   : {total_negatives_global:,} (Bird flights & Target-absent frames)")
    print("==================================================================")

if __name__ == "__main__":
    main()
