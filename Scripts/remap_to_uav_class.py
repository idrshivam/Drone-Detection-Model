#!/usr/bin/env python3
"""
remap_to_uav_class.py
=====================
Collapses all object classes (drone=0, helicopter=1, airplane=2) into a single
unified class:  0 → UAV

Reason: Class imbalance between drone / helicopter / airplane was skewing
        training metrics and making the model unstable.

What this script does:
  1. Walks every .txt label file under CuratedDataset/labels/{train,val,test}
  2. Replaces the class-id field (first token) with 0 on every non-empty line
  3. Rewrites data.yaml / dataset.yaml with nc=1, names=['UAV']
  4. Prints a full audit report (how many boxes remapped per original class)

Usage:
  python Scripts/remap_to_uav_class.py              # live run
  python Scripts/remap_to_uav_class.py --dry-run    # preview only
  python Scripts/remap_to_uav_class.py --dataset /path/to/dataset
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DS   = PROJECT_ROOT / "CuratedDataset"

ORIGINAL_CLASS_NAMES = {
    "0": "drone",
    "1": "helicopter",
    "2": "airplane",
}
NEW_CLASS_NAME = "UAV"


def remap_label_file(label_path, counters, dry_run):
    try:
        raw = label_path.read_text(errors="ignore")
    except Exception as e:
        print(f"  [WARN] Cannot read {label_path}: {e}")
        return 0

    lines     = [l.strip() for l in raw.splitlines() if l.strip()]
    new_lines = []
    changed   = 0

    for line in lines:
        parts = line.split()
        if not parts:
            continue
        orig_cls = parts[0]
        counters[orig_cls] += 1
        if orig_cls != "0":
            changed += 1
        new_lines.append("0 " + " ".join(parts[1:]))

    if not dry_run:
        label_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))

    return changed


def remap_split(labels_dir, split_name, counters, dry_run):
    if not labels_dir.exists():
        print(f"  [SKIP] {split_name}: labels dir not found -> {labels_dir}")
        return 0, 0

    txt_files = sorted(labels_dir.glob("*.txt"))
    total_files   = len(txt_files)
    total_changed = 0

    for f in txt_files:
        total_changed += remap_label_file(f, counters, dry_run)

    tag = "[DRY-RUN] " if dry_run else ""
    print(f"  {tag}{split_name:8s}: {total_files:6d} label files  |  {total_changed:6d} lines remapped")
    return total_files, total_changed


def update_yaml(dataset_root, dry_run):
    yaml_candidates = list(dataset_root.glob("*.yaml")) + list(dataset_root.glob("*.yml"))

    new_yaml = (
        "# Drone Detection Dataset -- Single-Class UAV Configuration\n"
        f"path: {dataset_root.as_posix()}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "test:  images/test\n"
        "\n"
        "nc: 1\n"
        "\n"
        "names:\n"
        "  - UAV\n"
    )

    if not yaml_candidates:
        target = dataset_root / "dataset.yaml"
        print(f"  [INFO] No yaml found -- will create {target.name}")
        yaml_candidates = [target]

    for yp in yaml_candidates:
        tag = "[DRY-RUN] " if dry_run else ""
        print(f"  {tag}Updating: {yp.name}")
        if not dry_run:
            yp.write_text(new_yaml)


def main():
    parser = argparse.ArgumentParser(description="Remap all classes -> UAV (class 0)")
    parser.add_argument("--dataset",  type=Path, default=DEFAULT_DS,
                        help=f"Root of the CuratedDataset (default: {DEFAULT_DS})")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Scan and report only; do NOT write any files")
    args = parser.parse_args()

    ds_root  = args.dataset.resolve()
    dry_run  = args.dry_run

    print("=" * 60)
    print("  UAV Class Remap Tool")
    print("=" * 60)
    print(f"  Dataset : {ds_root}")
    print(f"  Mode    : {'DRY-RUN (no files changed)' if dry_run else 'LIVE (files will be modified)'}")
    print()

    if not ds_root.exists():
        print(f"[ERROR] Dataset root not found: {ds_root}")
        print("  Pass the correct path with --dataset /path/to/CuratedDataset")
        sys.exit(1)

    counters     = defaultdict(int)
    grand_files  = 0
    grand_changed = 0

    print("-" * 60)
    print("  Remapping label files ...")
    print("-" * 60)

    for split in ("train", "val", "test"):
        labels_dir = ds_root / "labels" / split
        f, c = remap_split(labels_dir, split, counters, dry_run)
        grand_files   += f
        grand_changed += c

    print()
    print("-" * 60)
    print("  Updating dataset YAML ...")
    print("-" * 60)
    update_yaml(ds_root, dry_run)

    print()
    print("-" * 60)
    print("  AUDIT REPORT -- Original class distribution")
    print("-" * 60)

    total_boxes = sum(counters.values())
    for cls_id in sorted(counters.keys(), key=lambda x: int(x) if x.isdigit() else 99):
        name  = ORIGINAL_CLASS_NAMES.get(cls_id, f"unknown({cls_id})")
        count = counters[cls_id]
        pct   = 100.0 * count / total_boxes if total_boxes else 0
        note  = " <- already UAV" if cls_id == "0" else " <- remapped to UAV"
        print(f"  Class {cls_id} ({name:12s}): {count:8,d} boxes  ({pct:5.1f}%){note}")

    print()
    print(f"  Total boxes      : {total_boxes:,}")
    print(f"  Total label files: {grand_files:,}")
    print(f"  Lines remapped   : {grand_changed:,}")
    print()

    if dry_run:
        print("  WARNING: DRY-RUN -- no files were modified.")
        print("     Remove --dry-run to apply changes.")
    else:
        print("  DONE! All labels now use class 0 (UAV).")
        print()
        print("  NEXT STEPS:")
        print("  1. Re-package dataset:  python Scripts/package_for_kaggle.py")
        print("  2. Upload new version to Kaggle.")
        print("  3. Training notebook reads nc from dataset.yaml automatically.")
    print("=" * 60)


if __name__ == "__main__":
    main()
