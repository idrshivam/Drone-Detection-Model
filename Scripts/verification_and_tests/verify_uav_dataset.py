#!/usr/bin/env python3
"""
verify_uav_dataset.py
=====================
Validates that both the CuratedDataset and the packaged local dataset
are strictly unified to single-class UAV (class 0) with valid configs.
"""

import os
import glob
from pathlib import Path
import yaml

def check_dataset(ds_path, name):
    print(f"\n==================================================")
    print(f" Checking {name}: {ds_path}")
    print(f"==================================================")
    if not os.path.exists(ds_path):
        print(f"  [FAIL] Path does not exist!")
        return False

    yaml_candidates = [Path(ds_path) / "data.yaml", Path(ds_path) / "dataset.yaml"]
    for yf in yaml_candidates:
        if yf.exists():
            with open(yf) as f:
                cfg = yaml.safe_load(f)
            nc = cfg.get("nc")
            names = cfg.get("names")
            print(f"  ✓ {yf.name}: nc={nc}, names={names}")
            if nc != 1 or names != ["UAV"]:
                print(f"    [WARN] Expected nc=1, names=['UAV']")

    classes = set()
    total_files = 0
    total_boxes = 0
    empty_files = 0

    for split in ["train", "val", "test"]:
        split_dir = os.path.join(ds_path, "labels", split)
        files = glob.glob(os.path.join(split_dir, "*.txt"))
        split_boxes = 0
        split_empty = 0
        split_classes = set()

        for f in files:
            total_files += 1
            has_box = False
            with open(f, "r") as fp:
                for line in fp:
                    parts = line.strip().split()
                    if parts:
                        has_box = True
                        cls_id = parts[0]
                        split_classes.add(cls_id)
                        classes.add(cls_id)
                        split_boxes += 1
                        total_boxes += 1
            if not has_box:
                split_empty += 1
                empty_files += 1

        print(f"  Split {split:5s}: {len(files):6,d} files | {split_boxes:7,d} boxes | {split_empty:6,d} empty (negatives) | classes: {sorted(list(split_classes))}")

    print(f"\n  Summary for {name}:")
    print(f"    Total label files: {total_files:,}")
    print(f"    Total boxes      : {total_boxes:,}")
    print(f"    Empty / Negatives: {empty_files:,}")
    print(f"    All classes seen : {sorted(list(classes))}")
    if classes == {"0"}:
        print(f"    [PASS] Strictly class 0 (UAV) across all splits!")
        return True
    else:
        print(f"    [FAIL] Non-UAV class IDs present: {classes}")
        return False

if __name__ == "__main__":
    p1 = "/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset"
    p2 = "/home/aman-singh-bhadoriya/DroneDetectionDataset"
    res1 = check_dataset(p1, "CuratedDataset (Source)")
    res2 = check_dataset(p2, "Packaged Dataset (Local System)")
    if res1 and res2:
        print("\n🎉 ALL CHECKS PASSED: Dataset is 100% unified to single-class UAV!")
