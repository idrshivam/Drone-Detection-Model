"""
IR Frame Extraction Script — Anti-UAV-RGBT-300 → IR_dataset
============================================================
Extracts infrared.mp4 frames from each sequence folder in
Anti-UAV-RGBT-300/{train,val,test} and saves them as JPEG
images alongside YOLO-format bounding-box label files.

Key behaviours:
  • RESUME SAFE  — already-extracted images are skipped; safe
                   to re-run after an interruption.
  • ONLY DRONE FRAMES — frames where exist[i] == 0 are skipped
                         (no drone visible); no empty-label clutter.
  • CLAMPED BOXES — normalised coords are hard-clamped to [0, 1]
                    to guard against annotation rounding errors.
  • CLASS ID = 0   — aligned with the project's 3-class scheme
                    (0: drone, 1: helicopter, 2: airplane).
  • JPEG QUALITY 95 — high quality to preserve fine IR detail.
"""

import os
import sys
import json
import time
import cv2

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────

RGBT_ROOT = (
    "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/"
    "Aman@idr-DroneDetectionModel/newDatasets/Anti-UAV-RGBT-300"
)

IR_ROOT = (
    "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/"
    "Aman@idr-DroneDetectionModel/newDatasets/Anti_UAV_1/IR_dataset"
)

SPLITS = ["train", "val", "test"]

JPEG_QUALITY = 95

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def process_sequence(seq_path, seq_name, out_img_dir, out_lbl_dir):
    """Extract all drone-visible IR frames from one sequence."""
    stats = {
        "extracted": 0,
        "skipped_no_drone": 0,
        "skipped_existing": 0,
        "skipped_bad_bbox": 0,
        "errors": 0,
    }

    video_path = os.path.join(seq_path, "infrared.mp4")
    json_path  = os.path.join(seq_path, "infrared.json")

    if not os.path.isfile(video_path):
        print(f"  [SKIP] infrared.mp4 missing: {seq_name}")
        stats["errors"] += 1
        return stats

    if not os.path.isfile(json_path):
        print(f"  [SKIP] infrared.json missing: {seq_name}")
        stats["errors"] += 1
        return stats

    with open(json_path, "r") as f:
        ann = json.load(f)

    exist_list   = ann["exist"]
    gt_rect_list = ann["gt_rect"]
    n_frames     = len(exist_list)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open video: {video_path}")
        stats["errors"] += 1
        return stats

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    for frame_idx in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames with no drone
        if exist_list[frame_idx] == 0:
            stats["skipped_no_drone"] += 1
            continue

        file_stem = f"{seq_name}_{frame_idx:06d}"
        img_out   = os.path.join(out_img_dir, file_stem + ".jpg")
        lbl_out   = os.path.join(out_lbl_dir, file_stem + ".txt")

        # RESUME: skip if already done
        if os.path.isfile(img_out) and os.path.isfile(lbl_out):
            stats["skipped_existing"] += 1
            continue

        # Validate bbox
        bbox = gt_rect_list[frame_idx]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            stats["skipped_bad_bbox"] += 1
            continue

        px, py, pw, ph = bbox
        if pw <= 0 or ph <= 0:
            stats["skipped_bad_bbox"] += 1
            continue

        # Convert to YOLO normalised xywh
        x_center = clamp((px + pw / 2.0) / frame_w)
        y_center = clamp((py + ph / 2.0) / frame_h)
        w_norm   = clamp(pw / frame_w)
        h_norm   = clamp(ph / frame_h)

        # Save image
        cv2.imwrite(img_out, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

        # Save label (class 0 = drone)
        with open(lbl_out, "w") as lf:
            lf.write(f"0 {x_center:.8f} {y_center:.8f} {w_norm:.8f} {h_norm:.8f}\n")

        stats["extracted"] += 1

    cap.release()
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 65)
    print("  IR Frame Extraction — Anti-UAV-RGBT-300 → IR_dataset")
    print("=" * 65)

    grand = {"extracted": 0, "skipped_nd": 0, "skipped_ex": 0, "bad_bbox": 0, "errors": 0}

    for split in SPLITS:
        split_src = os.path.join(RGBT_ROOT, split)

        if not os.path.isdir(split_src):
            print(f"\n[WARNING] Split source not found, skipping: {split_src}")
            continue

        out_img = os.path.join(IR_ROOT, "images", split)
        out_lbl = os.path.join(IR_ROOT, "labels", split)
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)

        sequences = sorted([
            d for d in os.listdir(split_src)
            if os.path.isdir(os.path.join(split_src, d))
        ])

        print(f"\n{'─' * 65}")
        print(f"  SPLIT: {split.upper()} — {len(sequences)} sequences")
        print(f"{'─' * 65}")

        split_extracted = 0
        split_start = time.time()

        for seq_i, seq_name in enumerate(sequences, start=1):
            seq_path = os.path.join(split_src, seq_name)
            t0 = time.time()

            stats = process_sequence(seq_path, seq_name, out_img, out_lbl)

            elapsed = time.time() - t0
            split_extracted        += stats["extracted"]
            grand["extracted"]     += stats["extracted"]
            grand["skipped_nd"]    += stats["skipped_no_drone"]
            grand["skipped_ex"]    += stats["skipped_existing"]
            grand["bad_bbox"]      += stats["skipped_bad_bbox"]
            grand["errors"]        += stats["errors"]

            print(
                f"  [{seq_i:3d}/{len(sequences)}] {seq_name:<30}  "
                f"saved={stats['extracted']:4d}  "
                f"no-drone={stats['skipped_no_drone']:4d}  "
                f"resume-skip={stats['skipped_existing']:4d}  "
                f"bad-bbox={stats['skipped_bad_bbox']:2d}  "
                f"({elapsed:.1f}s)"
            )
            sys.stdout.flush()

        elapsed_split = time.time() - split_start
        print(f"\n  ✔ {split.upper()} complete — {split_extracted:,} frames  ({elapsed_split:.0f}s)\n")

    print("=" * 65)
    print("  GRAND TOTAL SUMMARY")
    print("=" * 65)
    print(f"  Frames newly extracted   : {grand['extracted']:>10,}")
    print(f"  Already existed (skip)   : {grand['skipped_ex']:>10,}")
    print(f"  No-drone frames (skip)   : {grand['skipped_nd']:>10,}")
    print(f"  Bad bbox (skip)          : {grand['bad_bbox']:>10,}")
    print(f"  Sequence-level errors    : {grand['errors']:>10}")
    print("=" * 65)
    print("  EXTRACTION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
