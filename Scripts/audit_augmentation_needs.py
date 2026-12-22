"""
Targeted Augmentation Audit
============================
Categorizes every training image into augmentation groups based on:
  - Object scale (tiny / small / medium / large)
  - Image type (thermal_IR / low_res / standard_640 / high_res)
  - Class content (drone-only / helicopter / airplane / mixed / background)
  - Object density (sparse / dense)

Outputs a JSON report with per-group augmentation recommendations.
"""

import os
import json
import time
from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict
import numpy as np

def classify_image(img_path, lbl_path, img_w, img_h):
    """Classify a single image into augmentation categories."""
    
    # --- Image Type Classification ---
    max_dim = max(img_w, img_h)
    if max_dim <= 400:
        img_type = "thermal_IR"  # 320×256 FLIR-type
    elif max_dim <= 700:
        img_type = "standard_640"  # 640×640, 640×512
    elif max_dim <= 1400:
        img_type = "hd_1280"  # 1280×720
    elif max_dim <= 2200:
        img_type = "fullhd_1080p"  # 1920×1080
    else:
        img_type = "uhd_4k"  # 3840×2160+
    
    # --- Parse Labels ---
    classes_present = []
    box_scales_at_640 = []  # equivalent pixel sizes when resized to 640
    box_relative_areas = []
    native_box_sizes = []
    
    if not lbl_path.exists():
        return {
            "img_type": img_type,
            "class_group": "background_negative",
            "scale_group": "no_objects",
            "density": "empty",
            "native_res": f"{img_w}x{img_h}",
            "num_objects": 0,
            "min_box_640": 0,
            "median_box_640": 0,
            "max_box_640": 0,
        }
    
    with open(lbl_path, 'r') as f:
        lines = f.readlines()
    
    if not lines or all(l.strip() == '' for l in lines):
        return {
            "img_type": img_type,
            "class_group": "background_negative",
            "scale_group": "no_objects",
            "density": "empty",
            "native_res": f"{img_w}x{img_h}",
            "num_objects": 0,
            "min_box_640": 0,
            "median_box_640": 0,
            "max_box_640": 0,
        }
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        bw_rel = float(parts[3])
        bh_rel = float(parts[4])
        
        classes_present.append(cls_id)
        
        # Native pixel box dimensions
        bw_native = bw_rel * img_w
        bh_native = bh_rel * img_h
        equiv_native = np.sqrt(bw_native * bh_native)
        native_box_sizes.append(equiv_native)
        
        # At 640 (YOLO letterbox)
        scale_640 = 640.0 / max(img_w, img_h)
        equiv_640 = equiv_native * scale_640
        box_scales_at_640.append(equiv_640)
        
        box_relative_areas.append(bw_rel * bh_rel)
    
    if not box_scales_at_640:
        return {
            "img_type": img_type,
            "class_group": "background_negative",
            "scale_group": "no_objects",
            "density": "empty",
            "native_res": f"{img_w}x{img_h}",
            "num_objects": 0,
            "min_box_640": 0,
            "median_box_640": 0,
            "max_box_640": 0,
        }
    
    box_arr = np.array(box_scales_at_640)
    min_box = float(np.min(box_arr))
    median_box = float(np.median(box_arr))
    max_box = float(np.max(box_arr))
    
    # --- Scale Group (based on SMALLEST object in image) ---
    if min_box < 16:
        scale_group = "has_tiny_objects"  # <16px at 640
    elif min_box < 32:
        scale_group = "has_small_objects"  # 16-32px at 640
    elif min_box < 96:
        scale_group = "medium_objects_only"  # 32-96px
    else:
        scale_group = "large_objects_only"  # >96px
    
    # --- Class Group ---
    unique_classes = set(classes_present)
    if len(unique_classes) > 1:
        class_group = "multi_class"
    elif 0 in unique_classes:
        class_group = "drone_only"
    elif 1 in unique_classes:
        class_group = "helicopter_only"
    elif 2 in unique_classes:
        class_group = "airplane_only"
    else:
        class_group = "unknown"
    
    # --- Density ---
    num_objects = len(box_scales_at_640)
    if num_objects == 1:
        density = "single_object"
    elif num_objects <= 3:
        density = "sparse"
    elif num_objects <= 10:
        density = "moderate"
    else:
        density = "dense"
    
    return {
        "img_type": img_type,
        "class_group": class_group,
        "scale_group": scale_group,
        "density": density,
        "native_res": f"{img_w}x{img_h}",
        "num_objects": num_objects,
        "min_box_640": round(min_box, 1),
        "median_box_640": round(median_box, 1),
        "max_box_640": round(max_box, 1),
    }


def main():
    curated = Path('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset')
    train_img_dir = curated / 'images' / 'train'
    train_lbl_dir = curated / 'labels' / 'train'
    
    img_files = sorted(train_img_dir.glob('*'))
    total = len(img_files)
    print(f"Total training images: {total}")
    
    # Counters for each dimension
    img_type_counter = Counter()
    class_group_counter = Counter()
    scale_group_counter = Counter()
    density_counter = Counter()
    
    # Cross-tabulation: (img_type, scale_group) → count
    cross_tab = Counter()
    
    # Track specific augmentation-need groups
    needs_scale_down = 0       # Large objects only → would benefit from scale-down
    needs_small_obj_boost = 0  # Has tiny/small objects → needs copy-paste / careful handling
    thermal_images = 0         # Must NOT get HSV color augmentation
    rare_class_images = 0      # Helicopter or airplane → needs oversampling
    highres_crop_candidates = 0  # 1080p/4K with small objects → could benefit from strategic crops
    already_optimal = 0        # Standard 640, medium objects → minimal augmentation needed
    
    # Per-class box count tracking
    per_class_scale_dist = defaultdict(list)  # class_id → list of box sizes at 640
    
    start = time.time()
    errors = 0
    
    for idx, img_path in enumerate(img_files):
        if idx % 5000 == 0 and idx > 0:
            elapsed = time.time() - start
            rate = idx / elapsed
            eta = (total - idx) / rate
            print(f"  Processed {idx}/{total} ({idx/total*100:.1f}%) — {rate:.0f} img/s — ETA: {eta:.0f}s")
        
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            errors += 1
            continue
        
        lbl_path = train_lbl_dir / (img_path.stem + '.txt')
        info = classify_image(img_path, lbl_path, img_w, img_h)
        
        img_type_counter[info["img_type"]] += 1
        class_group_counter[info["class_group"]] += 1
        scale_group_counter[info["scale_group"]] += 1
        density_counter[info["density"]] += 1
        cross_tab[(info["img_type"], info["scale_group"])] += 1
        
        # Augmentation need classification
        if info["scale_group"] == "large_objects_only":
            needs_scale_down += 1
        if info["scale_group"] in ("has_tiny_objects", "has_small_objects"):
            needs_small_obj_boost += 1
        if info["img_type"] == "thermal_IR":
            thermal_images += 1
        if info["class_group"] in ("helicopter_only", "airplane_only"):
            rare_class_images += 1
        if info["img_type"] in ("fullhd_1080p", "uhd_4k") and info["scale_group"] in ("has_tiny_objects", "has_small_objects"):
            highres_crop_candidates += 1
        if info["img_type"] == "standard_640" and info["scale_group"] == "medium_objects_only":
            already_optimal += 1
        
        # Track per-class scale distributions
        if lbl_path.exists():
            with open(lbl_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0]))
                        bw = float(parts[3]) * img_w
                        bh = float(parts[4]) * img_h
                        scale_640 = 640.0 / max(img_w, img_h)
                        equiv = np.sqrt(bw * bh) * scale_640
                        per_class_scale_dist[cls_id].append(equiv)
    
    elapsed = time.time() - start
    print(f"\nCompleted in {elapsed:.1f}s ({errors} errors)")
    
    # Per-class scale statistics (Unified UAV)
    class_names = {0: "UAV"}
    per_class_stats = {}
    for cls_id, sizes in per_class_scale_dist.items():
        arr = np.array(sizes)
        per_class_stats[class_names.get(cls_id, f"cls_{cls_id}")] = {
            "total_boxes": len(arr),
            "min_px": round(float(np.min(arr)), 1),
            "p10": round(float(np.percentile(arr, 10)), 1),
            "p25": round(float(np.percentile(arr, 25)), 1),
            "median": round(float(np.median(arr)), 1),
            "p75": round(float(np.percentile(arr, 75)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "max_px": round(float(np.max(arr)), 1),
            "pct_sub16": round(float(np.sum(arr < 16)) / len(arr) * 100, 2),
            "pct_sub32": round(float(np.sum(arr < 32)) / len(arr) * 100, 2),
            "pct_32_96": round(float(np.sum((arr >= 32) & (arr < 96))) / len(arr) * 100, 2),
            "pct_gt96": round(float(np.sum(arr >= 96)) / len(arr) * 100, 2),
        }
    
    # Build final report
    report = {
        "summary": {
            "total_images": total,
            "errors": errors,
            "processing_time_seconds": round(elapsed, 1),
        },
        "image_type_distribution": dict(img_type_counter.most_common()),
        "class_group_distribution": dict(class_group_counter.most_common()),
        "scale_group_distribution": dict(scale_group_counter.most_common()),
        "density_distribution": dict(density_counter.most_common()),
        "cross_tabulation_imgtype_x_scalegroup": {
            f"{it}|{sg}": cnt 
            for (it, sg), cnt in sorted(cross_tab.items(), key=lambda x: -x[1])
        },
        "per_class_scale_statistics": per_class_stats,
        "augmentation_need_groups": {
            "needs_scale_down_augmentation": {
                "count": needs_scale_down,
                "pct": round(needs_scale_down / total * 100, 2),
                "description": "Images with ONLY large objects (>96px). Scale-down augmentation would simulate distance."
            },
            "needs_small_object_boost": {
                "count": needs_small_obj_boost,
                "pct": round(needs_small_obj_boost / total * 100, 2),
                "description": "Images with tiny/small objects (<32px). These genuinely benefit from copy-paste and careful handling."
            },
            "thermal_IR_no_color_aug": {
                "count": thermal_images,
                "pct": round(thermal_images / total * 100, 2),
                "description": "Thermal/IR images. Must NOT receive HSV color augmentation. Only geometric + scale."
            },
            "rare_class_oversample": {
                "count": rare_class_images,
                "pct": round(rare_class_images / total * 100, 2),
                "description": "Helicopter-only or airplane-only images. Need oversampling to counter class imbalance."
            },
            "highres_with_small_objects": {
                "count": highres_crop_candidates,
                "pct": round(highres_crop_candidates / total * 100, 2),
                "description": "1080p/4K images with small objects. Strategic object-centered crops would preserve detail."
            },
            "already_optimal_no_aug_needed": {
                "count": already_optimal,
                "pct": round(already_optimal / total * 100, 2),
                "description": "Standard 640px images with medium objects. Minimal augmentation — just geometric flips."
            },
            "background_negatives": {
                "count": class_group_counter.get("background_negative", 0),
                "pct": round(class_group_counter.get("background_negative", 0) / total * 100, 2),
                "description": "No-object background images. Essential for reducing false positives. No augmentation needed."
            }
        }
    }
    
    # Print summary
    print("\n" + "=" * 80)
    print("TARGETED AUGMENTATION AUDIT REPORT")
    print("=" * 80)
    
    print(f"\n📊 Image Type Distribution:")
    for k, v in img_type_counter.most_common():
        print(f"   {k:20s}: {v:6d} ({v/total*100:.1f}%)")
    
    print(f"\n🎯 Scale Group Distribution:")
    for k, v in scale_group_counter.most_common():
        print(f"   {k:25s}: {v:6d} ({v/total*100:.1f}%)")
    
    print(f"\n🏷️  Class Group Distribution:")
    for k, v in class_group_counter.most_common():
        print(f"   {k:25s}: {v:6d} ({v/total*100:.1f}%)")
    
    print(f"\n📦 Per-Class Scale Stats at 640px:")
    for cls_name, stats in per_class_stats.items():
        print(f"\n   {cls_name.upper()} ({stats['total_boxes']} boxes):")
        print(f"     Median: {stats['median']:.1f}px | Range: {stats['min_px']:.1f}–{stats['max_px']:.1f}px")
        print(f"     <16px: {stats['pct_sub16']:.1f}% | <32px: {stats['pct_sub32']:.1f}% | 32-96px: {stats['pct_32_96']:.1f}% | >96px: {stats['pct_gt96']:.1f}%")
    
    print(f"\n🔧 AUGMENTATION NEED GROUPS:")
    for group_name, info in report["augmentation_need_groups"].items():
        print(f"   {group_name:40s}: {info['count']:6d} ({info['pct']:.1f}%) — {info['description'][:60]}")
    
    # Save
    output_path = curated / 'augmentation_audit_report.json'
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Full report saved to: {output_path}")


if __name__ == '__main__':
    main()
