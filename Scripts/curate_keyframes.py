#!/usr/bin/env python3
"""
=============================================================================
  KEYFRAME CURATION SCRIPT — Production Drone Detection Pipeline
=============================================================================
  Author  : Senior CV Engineer pipeline (automated)
  Purpose : Deduplicate video-sourced datasets using SSIM-based keyframe
            extraction, while preserving 100% of static image datasets.
            Produces a curated master dataset optimised for YOLO training.

  Strategy (3-Layer):
    Layer 1 — SSIM-based motion-aware keyframe extraction
              Only keep frames that are visually distinct from the last
              accepted frame (SSIM < threshold on 128×128 thumbnails).
    Layer 2 — Per-sequence cap
              No single video sequence can contribute more than MAX_PER_SEQ
              frames. If a sequence still has too many after SSIM filtering,
              we apply uniform stride subsampling on the survivors.
    Layer 3 — Full preservation of static (non-video) datasets
              These are already diverse and unique — every image is kept.

  Output:
    Creates a new directory structure:
      CuratedDataset/
        images/
          train/   val/   test/
        labels/
          train/   val/   test/
        data.yaml
        curation_report.txt

    Images and labels are SYMLINKED (not copied) to save disk space.
    The curation_report.txt contains full statistics.
=============================================================================
"""

import os
import sys
import json
import time
import shutil
import hashlib
import logging
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# ---------------------------------------------------------------------------
# Attempt to import image libraries; fall back gracefully
# ---------------------------------------------------------------------------
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ===========================================================================
# Configuration
# ===========================================================================
BASE_DIR = Path("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel")
DATASETS_DIR = BASE_DIR / "newDatasets"
OUTPUT_DIR = BASE_DIR / "CuratedDataset"

# SSIM threshold: frames with SSIM > this vs. the last kept frame are DROPPED.
# 0.92 is a sweet spot — keeps frames where the drone moved noticeably or
# background changed, drops near-identical consecutive frames.
SSIM_THRESHOLD = 0.92

# Thumbnail size for SSIM comparison (fast & memory-efficient)
THUMB_SIZE = (128, 128)

# Maximum frames any single video sequence can contribute
MAX_PER_SEQUENCE = 600

# Minimum frames per sequence (don't drop entire short sequences)
MIN_PER_SEQUENCE = 5

# Number of parallel workers for SSIM computation
NUM_WORKERS = 4

# Class mapping (canonical — single unified class for class balance)
CLASS_NAMES = {0: "UAV"}

# ===========================================================================
# Logging
# ===========================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("keyframe_curator")


# ===========================================================================
# Dataset Registry — defines every dataset, its type, and its path layout
# ===========================================================================
def get_dataset_registry():
    """
    Returns an ordered list of dataset definitions.
    Each entry:
      - name           : human-readable name
      - type           : "video" (needs SSIM dedup) or "static" (keep 100%)
      - base_path      : root path of the dataset
      - img_layout     : how images are organized
      - lbl_layout     : how labels are organized
      - seq_pattern    : regex/callable to extract sequence ID from filename
      - splits         : which splits exist
    """
    datasets = []

    # -----------------------------------------------------------------------
    # 1. Anti_UAV_1 RGB  (VIDEO — 200,368 frames)
    #    Naming: 20190925_101846_1_1_000000.jpg
    #    Sequence ID = everything before the last _NNNNNN
    # -----------------------------------------------------------------------
    datasets.append({
        "name": "Anti_UAV_1_RGB",
        "type": "video",
        "base_path": DATASETS_DIR / "Anti_UAV_1" / "dataset",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val"],
        "seq_extractor": lambda fname: "_".join(fname.rsplit("_", 1)[0].split("_")),
        # e.g. "20190925_101846_1_1" from "20190925_101846_1_1_000005.jpg"
    })

    # -----------------------------------------------------------------------
    # 2. Anti_UAV_1 IR  (VIDEO — 292,915 frames)
    #    Same naming convention as RGB
    # -----------------------------------------------------------------------
    datasets.append({
        "name": "Anti_UAV_1_IR",
        "type": "video",
        "base_path": DATASETS_DIR / "Anti_UAV_1" / "IR_dataset",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val", "test"],
        "seq_extractor": lambda fname: "_".join(fname.rsplit("_", 1)[0].split("_")),
    })

    # -----------------------------------------------------------------------
    # 3. Drone-detection-dataset-master (VIDEO — 203,328 frames)
    #    Naming: IR_AIRPLANE_001_000000.jpg  or  V_DRONE_017_000123.jpg
    #    Sequence ID = everything before the last _NNNNNN
    # -----------------------------------------------------------------------
    datasets.append({
        "name": "Drone_Detection_Master",
        "type": "video",
        "base_path": DATASETS_DIR / "Drone-detection-dataset-master" / "extracted_yolo_dataset",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val", "test"],
        "seq_extractor": lambda fname: "_".join(fname.rsplit("_", 1)[0].split("_")),
    })

    # -----------------------------------------------------------------------
    # 4. UAVfly_Labeled (VIDEO-like — 9,661 frames from DJI sequences)
    #    Naming: uavfly_DJI_0004_000001.jpg
    #    Sequence ID = e.g. "uavfly_DJI_0004"
    # -----------------------------------------------------------------------
    datasets.append({
        "name": "UAVfly_Labeled",
        "type": "video",
        "base_path": DATASETS_DIR / "UAVfly_Labeled",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val"],
        "seq_extractor": lambda fname: "_".join(fname.rsplit("_", 1)[0].split("_")),
    })

    # -----------------------------------------------------------------------
    # 5. UAVDB_clean (VIDEO-like — 3,572 frames)
    #    Naming: d1c0_102.jpg
    #    Sequence ID = e.g. "d1c0"
    # -----------------------------------------------------------------------
    datasets.append({
        "name": "UAVDB_clean",
        "type": "video",
        "base_path": DATASETS_DIR / "UAVDB_clean",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val"],
        "seq_extractor": lambda fname: fname.rsplit("_", 1)[0],
    })

    # -----------------------------------------------------------------------
    # STATIC DATASETS — kept 100% as-is
    # -----------------------------------------------------------------------

    # 6. Bird_vs_Drone_dataset (20,952 images)
    datasets.append({
        "name": "Bird_vs_Drone",
        "type": "static",
        "base_path": DATASETS_DIR / "Bird_vs_Drone_dataset" / "Dataset",
        "img_dir": "images",  # under split dirs: train/images, valid/images, test/images
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,  # layout is split/images/ not images/split/
    })

    # 7. DataSet1 (4,834 images) — split-first layout: train/images/
    datasets.append({
        "name": "DataSet1",
        "type": "static",
        "base_path": DATASETS_DIR / "DataSet1",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,
    })

    # 8. DataSet2-A (6,229 images)
    datasets.append({
        "name": "DataSet2-A",
        "type": "static",
        "base_path": DATASETS_DIR / "DataSet2-A",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "val", "test"],
    })

    # 9. DroneImages-YOLO26 (4,834 images) — split-first layout: train/images/
    datasets.append({
        "name": "DroneImages-YOLO26",
        "type": "static",
        "base_path": DATASETS_DIR / "DroneImages-YOLO26",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "test"],
        "split_first": True,
    })

    # 10. DroneVSbirds-YOLO26 (2,920 images) — split-first layout
    datasets.append({
        "name": "DroneVSbirds-YOLO26",
        "type": "static",
        "base_path": DATASETS_DIR / "DroneVSbirds-YOLO26",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,
    })

    # 11. drone-vs-bird.v1i.yolo26 (1,967 images) — split-first layout
    datasets.append({
        "name": "drone-vs-bird-v1i",
        "type": "static",
        "base_path": DATASETS_DIR / "drone-vs-bird.v1i.yolo26",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,
    })

    # 12. DroneVSbirds2-YOLO26 (1,302 images — thermal IR) — split-first layout
    datasets.append({
        "name": "DroneVSbirds2-YOLO26",
        "type": "static",
        "base_path": DATASETS_DIR / "DroneVSbirds2-YOLO26",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,
    })

    # 13. Drones Detection.v6i.yolo26 (1,015 images) — split-first layout
    datasets.append({
        "name": "Drones_Detection_v6i",
        "type": "static",
        "base_path": DATASETS_DIR / "Drones Detection.v6i.yolo26",
        "img_dir": "images",
        "lbl_dir": "labels",
        "splits": ["train", "valid", "test"],
        "split_first": True,
    })

    return datasets


# ===========================================================================
# Image loading & SSIM computation
# ===========================================================================
def load_thumbnail(img_path, size=THUMB_SIZE):
    """Load an image as a grayscale thumbnail numpy array."""
    if HAS_CV2:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    elif HAS_PIL:
        try:
            img = Image.open(str(img_path)).convert("L").resize(size, Image.LANCZOS)
            return np.array(img)
        except Exception:
            return None
    return None


def compute_ssim(img_a, img_b):
    """Compute SSIM between two grayscale numpy arrays."""
    if HAS_SKIMAGE:
        return ssim(img_a, img_b, data_range=255)
    else:
        # Fallback: use normalized mean absolute difference as a proxy
        # Lower MAD = more similar (we invert to mimic SSIM where 1 = identical)
        mad = np.mean(np.abs(img_a.astype(float) - img_b.astype(float))) / 255.0
        return 1.0 - mad


def compute_pixel_diff(img_a, img_b):
    """
    Fast pixel difference metric (fallback when SSIM is too slow).
    Returns a similarity score in [0, 1] where 1 = identical.
    """
    diff = np.mean(np.abs(img_a.astype(np.float32) - img_b.astype(np.float32))) / 255.0
    return 1.0 - diff


# ===========================================================================
# Core Keyframe Selection
# ===========================================================================
def select_keyframes_for_sequence(
    image_paths,
    ssim_threshold=SSIM_THRESHOLD,
    max_frames=MAX_PER_SEQUENCE,
    min_frames=MIN_PER_SEQUENCE,
):
    """
    Given a sorted list of image paths from a single video sequence,
    select keyframes using SSIM-based deduplication + per-sequence cap.

    Returns:
        list of Path objects — the selected keyframe image paths.
    """
    if len(image_paths) <= min_frames:
        # Very short sequence — keep everything
        return list(image_paths)

    selected = []
    last_thumb = None

    for img_path in image_paths:
        thumb = load_thumbnail(img_path)
        if thumb is None:
            # Can't load image — skip it
            continue

        if last_thumb is None:
            # Always keep the first frame
            selected.append(img_path)
            last_thumb = thumb
            continue

        # Compute similarity to the last accepted frame
        similarity = compute_ssim(last_thumb, thumb)

        if similarity < ssim_threshold:
            # This frame is visually distinct — keep it
            selected.append(img_path)
            last_thumb = thumb

    # Layer 2: Per-sequence cap
    if len(selected) > max_frames:
        # Too many keyframes even after SSIM — apply uniform stride
        stride = len(selected) / max_frames
        indices = [int(i * stride) for i in range(max_frames)]
        selected = [selected[i] for i in indices]

    # Ensure we keep at least min_frames (from uniform sampling if needed)
    if len(selected) < min_frames and len(image_paths) >= min_frames:
        stride = len(image_paths) / min_frames
        indices = [int(i * stride) for i in range(min_frames)]
        selected = [image_paths[i] for i in indices]

    return selected


# ===========================================================================
# Path resolution helpers
# ===========================================================================
def resolve_img_label_paths(dataset_def, split):
    """
    Given a dataset definition and a split name, return:
      (images_dir, labels_dir)
    accounting for different directory layouts.
    """
    base = dataset_def["base_path"]
    img_d = dataset_def["img_dir"]
    lbl_d = dataset_def["lbl_dir"]

    if dataset_def.get("split_first", False):
        # Layout: base/split/images/ and base/split/labels/
        images_dir = base / split / img_d
        labels_dir = base / split / lbl_d
    else:
        # Layout: base/images/split/ and base/labels/split/
        images_dir = base / img_d / split
        labels_dir = base / lbl_d / split

    return images_dir, labels_dir


def get_label_path_for_image(img_path, images_dir, labels_dir):
    """Given an image path, find the corresponding label path."""
    stem = img_path.stem
    label_file = labels_dir / f"{stem}.txt"
    return label_file


def natural_sort_key(path):
    """Sort filenames so that frame numbers are in numeric order."""
    import re
    parts = re.split(r'(\d+)', path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


# ===========================================================================
# Split name normalization
# ===========================================================================
def normalize_split(split_name):
    """Map various split names to canonical train/val/test."""
    mapping = {
        "train": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
    }
    return mapping.get(split_name.lower(), split_name.lower())


# ===========================================================================
# Main curation pipeline
# ===========================================================================
def curate_dataset(dry_run=False):
    """
    Main entry point. Processes all datasets, applies SSIM dedup to video
    datasets, and symlinks everything into the CuratedDataset output dir.
    """
    start_time = time.time()
    datasets = get_dataset_registry()

    # Statistics tracking
    stats = OrderedDict()
    total_original = 0
    total_curated = 0
    class_distribution = defaultdict(int)  # class_id -> count of bbox annotations

    # Create output directory structure
    output_base = OUTPUT_DIR
    for split in ["train", "val", "test"]:
        (output_base / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_base / "labels" / split).mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("  KEYFRAME CURATION PIPELINE — Starting")
    log.info("=" * 70)
    log.info(f"  Output directory  : {output_base}")
    log.info(f"  SSIM threshold    : {SSIM_THRESHOLD}")
    log.info(f"  Max per sequence  : {MAX_PER_SEQUENCE}")
    log.info(f"  Datasets to process: {len(datasets)}")
    log.info("=" * 70)

    for ds_def in datasets:
        ds_name = ds_def["name"]
        ds_type = ds_def["type"]
        base_path = ds_def["base_path"]

        log.info("")
        log.info(f"{'─' * 60}")
        log.info(f"  Processing: {ds_name}  ({ds_type.upper()})")
        log.info(f"  Path: {base_path}")
        log.info(f"{'─' * 60}")

        if not base_path.exists():
            log.warning(f"  ⚠ Path does not exist, skipping: {base_path}")
            stats[ds_name] = {"original": 0, "curated": 0, "type": ds_type, "skipped": True}
            continue

        ds_original = 0
        ds_curated = 0
        ds_sequences = 0

        for split in ds_def["splits"]:
            canonical_split = normalize_split(split)
            images_dir, labels_dir = resolve_img_label_paths(ds_def, split)

            if not images_dir.exists():
                log.info(f"    Split '{split}' → images dir not found, skipping")
                continue

            # Collect all image files
            img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
            all_images = sorted(
                [f for f in images_dir.iterdir()
                 if f.is_file() and f.suffix.lower() in img_extensions],
                key=natural_sort_key,
            )

            if not all_images:
                log.info(f"    Split '{split}' → no images found")
                continue

            ds_original += len(all_images)
            log.info(f"    Split '{split}' → {len(all_images):,} images found")

            # =================================================================
            # VIDEO datasets: SSIM-based keyframe extraction
            # =================================================================
            if ds_type == "video":
                seq_extractor = ds_def["seq_extractor"]

                # Group images by sequence
                sequences = defaultdict(list)
                for img_path in all_images:
                    seq_id = seq_extractor(img_path.stem)
                    sequences[seq_id].append(img_path)

                ds_sequences += len(sequences)
                selected_images = []

                log.info(f"      {len(sequences)} sequences detected")

                for seq_id, seq_images in sorted(sequences.items()):
                    # Images should already be sorted by natural_sort_key,
                    # but re-sort within sequence to be safe
                    seq_images.sort(key=natural_sort_key)

                    keyframes = select_keyframes_for_sequence(
                        seq_images,
                        ssim_threshold=SSIM_THRESHOLD,
                        max_frames=MAX_PER_SEQUENCE,
                        min_frames=MIN_PER_SEQUENCE,
                    )
                    selected_images.extend(keyframes)

                    if len(seq_images) > 50:  # Only log for non-trivial sequences
                        reduction = (1 - len(keyframes) / len(seq_images)) * 100
                        log.info(
                            f"        Seq '{seq_id}': "
                            f"{len(seq_images):,} → {len(keyframes):,} keyframes "
                            f"({reduction:.0f}% reduced)"
                        )

            # =================================================================
            # STATIC datasets: keep everything
            # =================================================================
            else:
                selected_images = all_images

            # =================================================================
            # Create symlinks for selected images + labels
            # =================================================================
            linked_count = 0
            skipped_no_label = 0

            for img_path in selected_images:
                # Prefix with dataset name to avoid filename collisions
                safe_name = f"{ds_name}__{img_path.name}"
                stem = img_path.stem
                safe_label_name = f"{ds_name}__{stem}.txt"

                out_img = output_base / "images" / canonical_split / safe_name
                out_lbl = output_base / "labels" / canonical_split / safe_label_name

                label_path = get_label_path_for_image(img_path, images_dir, labels_dir)

                if not dry_run:
                    # Remove existing symlink if re-running
                    if out_img.exists() or out_img.is_symlink():
                        out_img.unlink()
                    if out_lbl.exists() or out_lbl.is_symlink():
                        out_lbl.unlink()

                    # Symlink image
                    os.symlink(str(img_path.resolve()), str(out_img))

                    # Symlink or create empty label
                    if label_path.exists():
                        # Track class distribution from the label
                        try:
                            content = label_path.read_text().strip()
                            if content:
                                for line in content.split("\n"):
                                    parts = line.strip().split()
                                    if parts:
                                        cls_id = int(parts[0])
                                        class_distribution[cls_id] += 1
                            os.symlink(str(label_path.resolve()), str(out_lbl))
                        except Exception:
                            os.symlink(str(label_path.resolve()), str(out_lbl))
                    else:
                        # Create empty label (negative sample / background)
                        out_lbl.touch()
                        skipped_no_label += 1

                linked_count += 1

            ds_curated += linked_count
            log.info(
                f"      → Symlinked {linked_count:,} image-label pairs "
                f"to {canonical_split}/"
            )
            if skipped_no_label > 0:
                log.info(f"        ({skipped_no_label} images had no label → empty label created)")

        # Record stats
        reduction = (1 - ds_curated / max(ds_original, 1)) * 100
        stats[ds_name] = {
            "original": ds_original,
            "curated": ds_curated,
            "reduction_pct": reduction,
            "type": ds_type,
            "sequences": ds_sequences if ds_type == "video" else 0,
        }
        total_original += ds_original
        total_curated += ds_curated

        if ds_type == "video":
            log.info(
                f"  ✓ {ds_name}: {ds_original:,} → {ds_curated:,} "
                f"({reduction:.1f}% reduced, {ds_sequences} sequences)"
            )
        else:
            log.info(f"  ✓ {ds_name}: {ds_original:,} → {ds_curated:,} (100% kept)")

    # =======================================================================
    # Generate data.yaml
    # =======================================================================
    data_yaml_content = f"""# Curated Drone Detection Dataset
# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# Total images: {total_curated:,} (curated from {total_original:,})
# SSIM threshold: {SSIM_THRESHOLD}, max per sequence: {MAX_PER_SEQUENCE}

path: {output_base}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_NAMES)}
names: {list(CLASS_NAMES.values())}
"""

    if not dry_run:
        (output_base / "data.yaml").write_text(data_yaml_content)

    # =======================================================================
    # Final report
    # =======================================================================
    elapsed = time.time() - start_time

    # Count actual symlinks per split
    split_counts = {}
    for split in ["train", "val", "test"]:
        split_dir = output_base / "images" / split
        if split_dir.exists():
            split_counts[split] = len(list(split_dir.iterdir()))
        else:
            split_counts[split] = 0

    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("  CURATION REPORT")
    report_lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"  Elapsed: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"  SSIM Threshold       : {SSIM_THRESHOLD}")
    report_lines.append(f"  Max Per Sequence     : {MAX_PER_SEQUENCE}")
    report_lines.append(f"  Total Original       : {total_original:,}")
    report_lines.append(f"  Total Curated        : {total_curated:,}")
    report_lines.append(
        f"  Overall Reduction    : {(1 - total_curated/max(total_original,1))*100:.1f}%"
    )
    report_lines.append("")
    report_lines.append("  Split Distribution:")
    for split, count in split_counts.items():
        report_lines.append(f"    {split:>5s}: {count:>8,} images")
    report_lines.append("")
    report_lines.append("  Class Distribution (from labels):")
    for cls_id in sorted(class_distribution.keys()):
        cls_name = CLASS_NAMES.get(cls_id, f"unknown_{cls_id}")
        report_lines.append(f"    {cls_id}: {cls_name:>12s} → {class_distribution[cls_id]:>10,} annotations")
    report_lines.append("")
    report_lines.append("  Per-Dataset Breakdown:")
    report_lines.append(f"  {'Dataset':<30s} {'Type':<8s} {'Original':>10s} {'Curated':>10s} {'Reduction':>10s}")
    report_lines.append(f"  {'─'*30} {'─'*8} {'─'*10} {'─'*10} {'─'*10}")
    for ds_name, s in stats.items():
        if s.get("skipped"):
            report_lines.append(f"  {ds_name:<30s} {'SKIP':<8s} {'N/A':>10s} {'N/A':>10s} {'N/A':>10s}")
        else:
            report_lines.append(
                f"  {ds_name:<30s} {s['type']:<8s} {s['original']:>10,} "
                f"{s['curated']:>10,} {s['reduction_pct']:>9.1f}%"
            )
    report_lines.append(f"  {'─'*30} {'─'*8} {'─'*10} {'─'*10} {'─'*10}")
    report_lines.append(
        f"  {'TOTAL':<30s} {'':8s} {total_original:>10,} "
        f"{total_curated:>10,} {(1-total_curated/max(total_original,1))*100:>9.1f}%"
    )
    report_lines.append("")

    # Disk estimate
    avg_img_kb = 35  # typical YOLO training image
    estimated_gb = (total_curated * avg_img_kb) / (1024 * 1024)
    report_lines.append(f"  Estimated Dataset Size: ~{estimated_gb:.1f} GB")
    report_lines.append(f"  (Symlinked — no additional disk space used)")
    report_lines.append("")

    # Kaggle feasibility
    if total_curated <= 120000:
        report_lines.append("  ✅ KAGGLE FREE TIER: Dataset fits within 73 GB disk + 30h/week GPU quota")
        report_lines.append("     Expected training time: ~15-22 GPU hours for 50 epochs")
    else:
        report_lines.append("  ⚠️  KAGGLE FREE TIER: Dataset may be tight — consider further curation")
    report_lines.append("")
    report_lines.append("=" * 70)

    report_text = "\n".join(report_lines)
    log.info("\n" + report_text)

    if not dry_run:
        (output_base / "curation_report.txt").write_text(report_text)
        log.info(f"\n  Report saved to: {output_base / 'curation_report.txt'}")
        log.info(f"  data.yaml saved to: {output_base / 'data.yaml'}")

    return stats, total_original, total_curated


# ===========================================================================
# Integrity verification
# ===========================================================================
def verify_curated_dataset():
    """
    Post-curation verification:
    1. Every image symlink has a corresponding label symlink
    2. No broken symlinks
    3. No out-of-bounds or invalid label coordinates
    4. Class IDs are within expected range
    """
    log.info("\n" + "=" * 70)
    log.info("  POST-CURATION VERIFICATION")
    log.info("=" * 70)

    issues = []
    total_checked = 0

    for split in ["train", "val", "test"]:
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split

        if not img_dir.exists():
            continue

        for img_file in sorted(img_dir.iterdir()):
            if not img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            total_checked += 1
            stem = img_file.stem

            # Check image symlink resolves
            if img_file.is_symlink() and not img_file.resolve().exists():
                issues.append(f"BROKEN_SYMLINK: {img_file}")
                continue

            # Check corresponding label exists
            lbl_file = lbl_dir / f"{stem}.txt"
            if not lbl_file.exists() and not lbl_file.is_symlink():
                issues.append(f"MISSING_LABEL: {img_file.name}")
                continue

            # Check label symlink resolves
            if lbl_file.is_symlink() and not lbl_file.resolve().exists():
                issues.append(f"BROKEN_LABEL_SYMLINK: {lbl_file}")
                continue

            # Validate label content
            try:
                content = lbl_file.read_text().strip()
                if not content:
                    continue  # Empty label = negative sample, valid

                for line_num, line in enumerate(content.split("\n"), 1):
                    parts = line.strip().split()
                    if not parts:
                        continue

                    cls_id = int(parts[0])
                    if cls_id not in CLASS_NAMES:
                        issues.append(
                            f"INVALID_CLASS: {lbl_file.name}:{line_num} "
                            f"class={cls_id} (expected 0-{len(CLASS_NAMES)-1})"
                        )

                    # Check YOLO coordinate bounds
                    coords = [float(x) for x in parts[1:5]]
                    for i, c in enumerate(coords):
                        if c < 0 or c > 1.0:
                            issues.append(
                                f"OUT_OF_BOUNDS: {lbl_file.name}:{line_num} "
                                f"coord[{i}]={c}"
                            )
                            break

            except Exception as e:
                issues.append(f"PARSE_ERROR: {lbl_file.name}: {e}")

    if issues:
        log.warning(f"  ⚠ Found {len(issues)} issues:")
        for issue in issues[:20]:
            log.warning(f"    → {issue}")
        if len(issues) > 20:
            log.warning(f"    ... and {len(issues) - 20} more")
    else:
        log.info(f"  ✅ All {total_checked:,} image-label pairs verified clean")

    return issues


# ===========================================================================
# Entry point
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Curate drone detection dataset via SSIM keyframe extraction"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Simulate without creating symlinks"
    )
    parser.add_argument(
        "--ssim-threshold", type=float, default=SSIM_THRESHOLD,
        help=f"SSIM threshold for frame similarity (default: {SSIM_THRESHOLD})"
    )
    parser.add_argument(
        "--max-per-seq", type=int, default=MAX_PER_SEQUENCE,
        help=f"Maximum frames per sequence (default: {MAX_PER_SEQUENCE})"
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Only run verification on an existing curated dataset"
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Remove existing CuratedDataset before starting"
    )
    args = parser.parse_args()

    # Update module-level config from CLI args
    this_module = sys.modules[__name__]
    this_module.SSIM_THRESHOLD = args.ssim_threshold
    this_module.MAX_PER_SEQUENCE = args.max_per_seq

    # Check dependencies
    if not HAS_CV2 and not HAS_PIL:
        log.error("Neither OpenCV nor Pillow is installed. Install one:")
        log.error("  pip install opencv-python-headless  (recommended)")
        log.error("  pip install Pillow")
        sys.exit(1)

    if not HAS_SKIMAGE:
        log.warning(
            "scikit-image not installed — using pixel-diff fallback instead of SSIM. "
            "For best results: pip install scikit-image"
        )

    if args.verify_only:
        verify_curated_dataset()
        return

    if args.clean and OUTPUT_DIR.exists():
        log.info(f"Cleaning existing output: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    # Run curation
    stats, total_orig, total_curated = curate_dataset(dry_run=args.dry_run)

    # Run verification
    if not args.dry_run:
        verify_curated_dataset()

    log.info("\n  ✅ Curation complete!")
    log.info(f"  {total_orig:,} → {total_curated:,} images")
    log.info(f"  Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
