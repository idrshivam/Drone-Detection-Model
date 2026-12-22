import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from collections import Counter, defaultdict
import json
import time

def audit_dataset(curated_path, sample_limit=5000):
    curated = Path(curated_path)
    train_img_dir = curated / 'images' / 'train'
    train_lbl_dir = curated / 'labels' / 'train'
    
    img_files = list(train_img_dir.glob('*'))
    total_imgs = len(img_files)
    print(f"Total train images: {total_imgs}")
    
    # We sample if needed, or if fast enough, check up to 5000
    if sample_limit and total_imgs > sample_limit:
        # Pick uniformly spaced samples across dataset to cover all sub-datasets
        step = total_imgs // sample_limit
        selected_files = img_files[::step][:sample_limit]
    else:
        selected_files = img_files

    print(f"Auditing {len(selected_files)} images across sub-datasets...")
    
    res_counter = Counter()
    dataset_source_counter = Counter()
    
    # Bbox tracking
    class_bbox_counts = Counter()
    
    # Native box dimensions: (sqrt(w*h))
    native_box_sizes = []
    box_relative_areas = []
    
    # Box sizes at 640x640
    box_sizes_640 = []
    # Box sizes at 1024x1024
    box_sizes_1024 = []
    
    # Track extreme small boxes
    sub8_at_640 = 0
    sub16_at_640 = 0
    sub32_at_640 = 0
    total_boxes = 0
    
    empty_background_images = 0
    
    start_time = time.time()
    for idx, img_path in enumerate(selected_files):
        # Resolve symlink to see source dataset
        try:
            real_path = img_path.resolve()
            # extract source dataset directory name
            parts = real_path.parts
            # Look for dataset name
            source_ds = "unknown"
            for i, p in enumerate(parts):
                if "Aman@idr-DroneDetectionModel" in p and i + 1 < len(parts):
                    source_ds = parts[i+1]
                    break
            dataset_source_counter[source_ds] += 1
        except Exception:
            dataset_source_counter["unknown"] += 1
            
        # Get image dimensions without decoding entire raster
        try:
            with Image.open(img_path) as im:
                w_img, h_img = im.size
                res_counter[(w_img, h_img)] += 1
        except Exception as e:
            continue
            
        # Corresponding label file
        lbl_file = train_lbl_dir / (img_path.stem + '.txt')
        if not lbl_file.exists():
            empty_background_images += 1
            continue
            
        try:
            with open(lbl_file, 'r') as f:
                lines = f.readlines()
        except Exception:
            continue
            
        if not lines:
            empty_background_images += 1
            continue
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            class_bbox_counts[cls_id] += 1
            
            # parts: cls, xc, yc, bw, bh (normalized)
            bw_rel = float(parts[3])
            bh_rel = float(parts[4])
            
            rel_area = bw_rel * bh_rel
            box_relative_areas.append(rel_area)
            
            # Native pixel dimensions
            bw_native = bw_rel * w_img
            bh_native = bh_rel * h_img
            equiv_native_side = np.sqrt(bw_native * bh_native)
            native_box_sizes.append(equiv_native_side)
            
            # Pixel dimensions when resized to fixed 640x640 (preserving aspect or stretched)
            # YOLO letterboxing: scale = 640 / max(w_img, h_img)
            scale_640 = 640.0 / max(w_img, h_img)
            equiv_640 = equiv_native_side * scale_640
            box_sizes_640.append(equiv_640)
            
            # Pixel dimensions at 1024x1024
            scale_1024 = 1024.0 / max(w_img, h_img)
            equiv_1024 = equiv_native_side * scale_1024
            box_sizes_1024.append(equiv_1024)
            
            total_boxes += 1
            if equiv_640 < 8:
                sub8_at_640 += 1
            if equiv_640 < 16:
                sub16_at_640 += 1
            if equiv_640 < 32:
                sub32_at_640 += 1

    elapsed = time.time() - start_time
    print(f"Processed {len(selected_files)} images in {elapsed:.2f}s")
    
    # Generate statistics
    box_sizes_640 = np.array(box_sizes_640)
    box_sizes_1024 = np.array(box_sizes_1024)
    native_box_sizes = np.array(native_box_sizes)
    
    report = {
        "total_images_audited": len(selected_files),
        "total_boxes_audited": total_boxes,
        "empty_background_images": empty_background_images,
        "class_bbox_counts": dict(class_bbox_counts),
        "top_resolutions": [
            {"res": f"{w}x{h}", "count": count, "pct": round(count / len(selected_files) * 100, 2)}
            for (w, h), count in res_counter.most_common(10)
        ],
        "sources": dict(dataset_source_counter.most_common(10)),
        "box_size_native_percentiles": {
            "min": float(np.min(native_box_sizes)) if len(native_box_sizes) else 0,
            "p10": float(np.percentile(native_box_sizes, 10)) if len(native_box_sizes) else 0,
            "p25": float(np.percentile(native_box_sizes, 25)) if len(native_box_sizes) else 0,
            "p50_median": float(np.percentile(native_box_sizes, 50)) if len(native_box_sizes) else 0,
            "p75": float(np.percentile(native_box_sizes, 75)) if len(native_box_sizes) else 0,
            "p90": float(np.percentile(native_box_sizes, 90)) if len(native_box_sizes) else 0,
            "max": float(np.max(native_box_sizes)) if len(native_box_sizes) else 0,
        },
        "coco_categories_at_640": {
            "tiny_sub16_px_count": sub16_at_640,
            "tiny_sub16_px_pct": round(sub16_at_640 / total_boxes * 100, 2) if total_boxes else 0,
            "sub8_px_count": sub8_at_640,
            "sub8_px_pct": round(sub8_at_640 / total_boxes * 100, 2) if total_boxes else 0,
            "coco_small_sub32_px_count": sub32_at_640,
            "coco_small_sub32_px_pct": round(sub32_at_640 / total_boxes * 100, 2) if total_boxes else 0,
            "coco_medium_32_to_96_pct": round(float(np.sum((box_sizes_640 >= 32) & (box_sizes_640 < 96))) / total_boxes * 100, 2) if total_boxes else 0,
            "coco_large_gt96_pct": round(float(np.sum(box_sizes_640 >= 96)) / total_boxes * 100, 2) if total_boxes else 0,
        },
        "coco_categories_at_1024": {
            "tiny_sub16_px_pct": round(float(np.sum(box_sizes_1024 < 16)) / total_boxes * 100, 2) if total_boxes else 0,
            "sub8_px_pct": round(float(np.sum(box_sizes_1024 < 8)) / total_boxes * 100, 2) if total_boxes else 0,
            "coco_small_sub32_px_pct": round(float(np.sum(box_sizes_1024 < 32)) / total_boxes * 100, 2) if total_boxes else 0,
            "coco_medium_32_to_96_pct": round(float(np.sum((box_sizes_1024 >= 32) & (box_sizes_1024 < 96))) / total_boxes * 100, 2) if total_boxes else 0,
            "coco_large_gt96_pct": round(float(np.sum(box_sizes_1024 >= 96)) / total_boxes * 100, 2) if total_boxes else 0,
        }
    }
    
    print("\n--- AUDIT RESULTS ---")
    print(json.dumps(report, indent=2))
    
    with open(curated / 'resolution_audit_results.json', 'w') as f:
        json.dump(report, f, indent=2)

if __name__ == '__main__':
    audit_dataset('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset', sample_limit=6000)
