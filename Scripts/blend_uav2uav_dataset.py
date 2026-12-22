#!/usr/bin/env python3
"""
=============================================================================
  BLEND UAV2UAV DATASET — Master Production Integration Script
=============================================================================
  Integrates the new high-resolution UAV-to-UAV drone detection dataset
  (10,001 image-annotation pairs across sequences 010 and 020) into:
    1. Main Repository Dataset: CuratedDataset (HDD - symlinked images + YOLO labels)
    2. Materialized Kaggle Dataset: DroneDetectionDataset (NVMe - physical files)

  Features:
    - Zero Data Leakage Temporal Splitting (70% train / 15% val / 15% test)
    - VOC XML to YOLO format normalization for single-class UAV (class ID 0)
    - Clean negative background sample handling (0-byte labels)
    - Strict 1:1 image-label parity check
    - Multi-threaded safe copying with transient I/O retry logic
    - Resumable: Skips already-processed files; safely overwrites partial files
    - Generates visual verification audit grid with rendered bounding boxes

  Usage:
    python3 Scripts/blend_uav2uav_dataset.py --dry-run
    python3 Scripts/blend_uav2uav_dataset.py
    python3 Scripts/blend_uav2uav_dataset.py --workers 6
    python3 Scripts/blend_uav2uav_dataset.py --skip-nvme   # Only symlink to HDD
=============================================================================
"""

import os
import sys
import time
import shutil
import argparse
import numpy as np
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & DEFAULT PATHS
# ─────────────────────────────────────────────────────────────────────────────
UAV2UAV_ROOT = Path('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/Uav2Uav')
SRC_IMG_DIR = UAV2UAV_ROOT / 'OneDrive_1_10-16-2026'
SRC_XML_DIR = UAV2UAV_ROOT / 'OneDrive_1_10-16-2026 (1)'

HDD_CURATED_DIR = Path('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset')
NVME_DATASET_DIR = Path('/home/aman-singh-bhadoriya/DroneDetectionDataset')

SEQUENCES = ['010', '020']
PREFIX = 'Uav2Uav'


def convert_voc_xml_to_yolo(xml_path: Path):
    """
    Parses Pascal VOC XML and converts to YOLO format:
    class_id x_center y_center width height (normalized)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_elem = root.find('size')
    img_w = float(size_elem.find('width').text)
    img_h = float(size_elem.find('height').text)

    yolo_lines = []
    boxes_raw = []

    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        bnd = obj.find('bndbox')
        xmin = float(bnd.find('xmin').text)
        ymin = float(bnd.find('ymin').text)
        xmax = float(bnd.find('xmax').text)
        ymax = float(bnd.find('ymax').text)

        # Coordinate clamping and validity check
        xmin = max(0.0, min(xmin, img_w))
        xmax = max(0.0, min(xmax, img_w))
        ymin = max(0.0, min(ymin, img_h))
        ymax = max(0.0, min(ymax, img_h))

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0 or bh <= 0:
            continue

        xc = xmin + bw / 2.0
        yc = ymin + bh / 2.0

        n_xc = min(max(xc / img_w, 0.0), 1.0)
        n_yc = min(max(yc / img_h, 0.0), 1.0)
        n_bw = min(max(bw / img_w, 0.0), 1.0)
        n_bh = min(max(bh / img_h, 0.0), 1.0)

        # Single class: 0 -> UAV
        yolo_lines.append(f"0 {n_xc:.6f} {n_yc:.6f} {n_bw:.6f} {n_bh:.6f}")
        boxes_raw.append((xmin, ymin, xmax, ymax))

    return yolo_lines, boxes_raw, (int(img_w), int(img_h))


def plan_partition():
    """
    Creates partition plan (70% train / 15% val / 15% test) per sequence.
    Guarantees temporal continuity with zero lookahead leakage.
    """
    plan = []
    for seq in SEQUENCES:
        img_folder = SRC_IMG_DIR / seq
        xml_folder = SRC_XML_DIR / seq

        if not img_folder.exists() or not xml_folder.exists():
            raise FileNotFoundError(f"Missing sequence directory: {seq}")

        imgs = sorted(list(img_folder.glob('*.jpg')))
        total = len(imgs)

        train_count = int(total * 0.70)
        val_count = int(total * 0.15)
        test_count = total - train_count - val_count

        print(f"Sequence {seq}: Total {total:,} frames -> Train: {train_count:,}, Val: {val_count:,}, Test: {test_count:,}", flush=True)

        for i, img_p in enumerate(imgs):
            xml_p = xml_folder / img_p.with_suffix('.xml').name
            if not xml_p.exists():
                raise FileNotFoundError(f"Missing XML for {img_p}")

            if i < train_count:
                split = 'train'
            elif i < train_count + val_count:
                split = 'val'
            else:
                split = 'test'

            new_stem = f"{PREFIX}__{img_p.stem}"
            plan.append({
                'seq': seq,
                'img_src': img_p,
                'xml_src': xml_p,
                'split': split,
                'new_stem': new_stem,
            })

    return plan


def process_item(item, sync_hdd=True, sync_nvme=True):
    """
    Converts XML to YOLO, writes label, symlinks to HDD Curated, and copies to NVMe SSD.
    """
    img_src = item['img_src']
    xml_src = item['xml_src']
    split = item['split']
    new_stem = item['new_stem']

    yolo_lines, boxes_raw, (w, h) = convert_voc_xml_to_yolo(xml_src)
    label_content = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")

    # 1. HDD CuratedDataset integration (Symlinked image + YOLO label)
    if sync_hdd:
        hdd_img_dst = HDD_CURATED_DIR / 'images' / split / f"{new_stem}.jpg"
        hdd_lbl_dst = HDD_CURATED_DIR / 'labels' / split / f"{new_stem}.txt"

        hdd_img_dst.parent.mkdir(parents=True, exist_ok=True)
        hdd_lbl_dst.parent.mkdir(parents=True, exist_ok=True)

        if hdd_img_dst.is_symlink() or hdd_img_dst.exists():
            hdd_img_dst.unlink()
        hdd_img_dst.symlink_to(img_src)
        hdd_lbl_dst.write_text(label_content)

    # 2. NVMe DroneDetectionDataset integration (Physical image + YOLO label)
    if sync_nvme:
        nvme_img_dst = NVME_DATASET_DIR / 'images' / split / f"{new_stem}.jpg"
        nvme_lbl_dst = NVME_DATASET_DIR / 'labels' / split / f"{new_stem}.txt"

        nvme_img_dst.parent.mkdir(parents=True, exist_ok=True)
        nvme_lbl_dst.parent.mkdir(parents=True, exist_ok=True)

        if not nvme_img_dst.exists() or nvme_img_dst.stat().st_size != img_src.stat().st_size:
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    shutil.copy2(str(img_src), str(nvme_img_dst))
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(0.5)

        nvme_lbl_dst.write_text(label_content)

    return {
        'split': split,
        'has_box': len(yolo_lines) > 0,
        'num_boxes': len(yolo_lines),
        'new_stem': new_stem,
    }


def render_verification_grid(sample_items, out_path: Path):
    """
    Renders sample images with overlay bounding boxes to visually confirm coordinates.
    """
    if not HAS_CV2:
        print("  ⚠️ OpenCV not installed. Skipping visual grid rendering.", flush=True)
        return

    print(f"\nRendering verification grid to: {out_path}...", flush=True)
    vis_imgs = []

    for item in sample_items:
        img = cv2.imread(str(item['img_src']))
        if img is None:
            continue
        _, boxes_raw, _ = convert_voc_xml_to_yolo(item['xml_src'])

        for (xmin, ymin, xmax, ymax) in boxes_raw:
            cv2.rectangle(img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 4)
            label_text = f"UAV ({int(xmax-xmin)}x{int(ymax-ymin)})"
            cv2.putText(img, label_text, (int(xmin), max(int(ymin)-15, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(img, f"{item['split'].upper()} | {item['new_stem']}", (40, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)

        thumb = cv2.resize(img, (960, 540))
        vis_imgs.append(thumb)

    if len(vis_imgs) >= 4:
        row1 = np.hstack(vis_imgs[:2])
        row2 = np.hstack(vis_imgs[2:4])
        grid = np.vstack([row1, row2])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), grid)
        print(f"  ✓ Verification grid saved: {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Blend Uav2Uav dataset into CuratedDataset and DroneDetectionDataset.")
    parser.add_argument('--dry-run', action='store_true', help="Perform validation and show split statistics without copying files.")
    parser.add_argument('--workers', type=int, default=4, help="Number of worker threads for parallel file transfer (default: 4).")
    parser.add_argument('--skip-hdd', action='store_true', help="Skip symlinking into HDD CuratedDataset.")
    parser.add_argument('--skip-nvme', action='store_true', help="Skip copying into NVMe DroneDetectionDataset.")
    args = parser.parse_args()

    print("\n" + "="*70, flush=True)
    print("  🚀 UAV2UAV MASTER INTEGRATION PIPELINE", flush=True)
    print("="*70, flush=True)
    print(f"  Source Images      : {SRC_IMG_DIR}", flush=True)
    print(f"  Source Annotations : {SRC_XML_DIR}", flush=True)
    print(f"  Target 1 (HDD)     : {HDD_CURATED_DIR} (Symlinks)", flush=True)
    print(f"  Target 2 (NVMe)    : {NVME_DATASET_DIR} (Physical Files)", flush=True)
    print(f"  Workers            : {args.workers}", flush=True)
    print(f"  Dry Run            : {args.dry_run}", flush=True)
    print("="*70 + "\n", flush=True)

    start_time = time.time()
    plan = plan_partition()
    print(f"\nTotal planned items to blend: {len(plan):,}", flush=True)

    if args.dry_run:
        train_n = sum(1 for p in plan if p['split'] == 'train')
        val_n = sum(1 for p in plan if p['split'] == 'val')
        test_n = sum(1 for p in plan if p['split'] == 'test')
        print("\n" + "─"*70, flush=True)
        print("  DRY RUN SUMMARY (No files written)", flush=True)
        print("─"*70, flush=True)
        print(f"  Planned Train : {train_n:,} ({train_n/len(plan)*100:.1f}%)", flush=True)
        print(f"  Planned Val   : {val_n:,} ({val_n/len(plan)*100:.1f}%)", flush=True)
        print(f"  Planned Test  : {test_n:,} ({test_n/len(plan)*100:.1f}%)", flush=True)
        print(f"  Total Frames  : {len(plan):,}", flush=True)
        print("─"*70 + "\n", flush=True)
        print("✓ Dry run complete. Everything is verified and ready to run.")
        return

    split_counts = Counter()
    total_boxes = 0
    negative_samples = 0
    completed = 0

    sync_hdd = not args.skip_hdd
    sync_nvme = not args.skip_nvme

    print(f"\nProcessing and transferring items with {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_item, item, sync_hdd, sync_nvme): item for item in plan}
        for future in as_completed(futures):
            res = future.result()
            split_counts[res['split']] += 1
            total_boxes += res['num_boxes']
            if not res['has_box']:
                negative_samples += 1
            completed += 1
            if completed % 1000 == 0 or completed == len(plan):
                elapsed = time.time() - start_time
                rate = completed / max(elapsed, 0.1)
                print(f"  ✓ Processed {completed:5d}/{len(plan)} items ({rate:.1f} items/s)...", flush=True)

    print("\n" + "─"*70, flush=True)
    print("  UAV2UAV INTEGRATION SUMMARY", flush=True)
    print("─"*70, flush=True)
    print(f"  Train items added : {split_counts['train']:,}", flush=True)
    print(f"  Val items added   : {split_counts['val']:,}", flush=True)
    print(f"  Test items added  : {split_counts['test']:,}", flush=True)
    print(f"  Total frames added: {completed:,}", flush=True)
    print(f"  Total target boxes: {total_boxes:,}", flush=True)
    print(f"  Negative samples  : {negative_samples:,}", flush=True)
    print("─"*70, flush=True)

    # Visual verification grid
    sample_items = [
        plan[100],                         # Seq 010 train
        plan[int(len(plan)*0.25)],         # Seq 010 val
        plan[int(len(plan)*0.50)],         # Seq 020 train
        plan[int(len(plan)*0.85)],         # Seq 020 test
    ]
    grid_path = Path('/home/aman-singh-bhadoriya/DroneDetectionDataset/uav2uav_blended_verified_grid.jpg')
    render_verification_grid(sample_items, grid_path)

    elapsed_tot = time.time() - start_time
    print(f"\n✨ Integration finished successfully in {elapsed_tot/60:.2f} minutes!\n", flush=True)


if __name__ == '__main__':
    main()
