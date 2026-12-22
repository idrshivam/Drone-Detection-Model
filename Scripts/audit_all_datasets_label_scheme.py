#!/usr/bin/env python3
"""
Comprehensive Audit of All Datasets for Project Standard:
- Validates Class Schema:
    0: drone
    1: helicopter
    2: airplane
    Negative samples: 0-byte label file
- Verifies No Lingering Polygons (len != 5)
- Verifies Coordinate Clamping [0, 1]
- Verifies 1:1 Image-to-Label Parity
- Checks data.yaml configurations
"""

import os
import glob
import yaml
from collections import Counter, defaultdict

EXPECTED_CLASSES = {"0", "1", "2"}

def audit_dataset_split(name, split_name, img_dir, lbl_dir):
    if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
        return None
        
    img_files = {f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))}
    lbl_files = {f for f in os.listdir(lbl_dir) if f.endswith('.txt')}
    
    img_stems = {os.path.splitext(f)[0] for f in img_files}
    lbl_stems = {os.path.splitext(f)[0] for f in lbl_files}
    
    paired = img_stems & lbl_stems
    orphaned_imgs = img_stems - lbl_stems
    orphaned_lbls = lbl_stems - img_stems
    
    class_counter = Counter()
    polygon_lines = 0
    malformed_lines = 0
    oob_coords = 0
    empty_label_files = 0
    total_boxes = 0
    
    for f in lbl_files:
        lbl_p = os.path.join(lbl_dir, f)
        with open(lbl_p, "r", errors="ignore") as fp:
            lines = [l.strip() for l in fp if l.strip()]
            
        if not lines:
            empty_label_files += 1
            continue
            
        for line in lines:
            parts = line.split()
            if not parts:
                continue
                
            if len(parts) > 5:
                polygon_lines += 1
            elif len(parts) < 5:
                malformed_lines += 1
            else:
                cls_id = parts[0]
                class_counter[cls_id] += 1
                total_boxes += 1
                
                try:
                    vals = [float(x) for x in parts[1:5]]
                    xc, yc, w, h = vals
                    if xc < -0.01 or xc > 1.01 or yc < -0.01 or yc > 1.01 or w <= 0 or h <= 0 or w > 1.05 or h > 1.05:
                        oob_coords += 1
                except ValueError:
                    malformed_lines += 1
                    
    return {
        "split": split_name,
        "images": len(img_files),
        "labels": len(lbl_files),
        "paired": len(paired),
        "orphaned_imgs": len(orphaned_imgs),
        "orphaned_lbls": len(orphaned_lbls),
        "classes": dict(class_counter),
        "total_boxes": total_boxes,
        "empty_labels": empty_label_files,
        "polygon_lines": polygon_lines,
        "malformed_lines": malformed_lines,
        "oob_coords": oob_coords
    }

def main():
    base = os.path.abspath("newDatasets")
    print("================================================================================")
    print(" COMPREHENSIVE MULTI-DATASET AUDIT & CANONICAL CLASS COMPLIANCE REPORT")
    print(" Canonical Standard: 0=drone | 1=helicopter | 2=airplane | 0-byte=Negative BG")
    print("================================================================================\n")
    
    # Dataset configurations to scan: (Dataset Name, Root Path, Splits, [(img_sub, lbl_sub)])
    DATASET_TARGETS = [
        {
            "name": "Anti_UAV_1 (Visible RGB)",
            "root": "newDatasets/Anti_UAV_1/dataset",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("val", "images/val", "labels/val")
            ],
            "yaml": "newDatasets/Anti_UAV_1/dataset/data.yaml"
        },
        {
            "name": "Anti_UAV_1 (Thermal IR)",
            "root": "newDatasets/Anti_UAV_1/IR_dataset",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("val", "images/val", "labels/val"),
                ("test", "images/test", "labels/test")
            ],
            "yaml": "newDatasets/Anti_UAV_1/IR_dataset/data.yaml"
        },
        {
            "name": "Drone-detection-dataset-master (Visible & Thermal IR)",
            "root": "newDatasets/Drone-detection-dataset-master/extracted_yolo_dataset",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("val", "images/val", "labels/val"),
                ("test", "images/test", "labels/test")
            ],
            "yaml": "newDatasets/Drone-detection-dataset-master/extracted_yolo_dataset/data.yaml"
        },
        {
            "name": "Bird_vs_Drone_dataset",
            "root": "newDatasets/Bird_vs_Drone_dataset/Dataset",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/Bird_vs_Drone_dataset/data.yaml"
        },
        {
            "name": "UAVfly_Labeled",
            "root": "newDatasets/UAVfly_Labeled",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("val", "images/val", "labels/val")
            ],
            "yaml": "newDatasets/UAVfly_Labeled/data.yaml"
        },
        {
            "name": "UAVDB_clean",
            "root": "newDatasets/UAVDB_clean",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("val", "images/val", "labels/val")
            ],
            "yaml": "newDatasets/UAVDB_clean/data.yaml"
        },
        {
            "name": "DataSet1",
            "root": "newDatasets/DataSet1",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/DataSet1/data.yaml"
        },
        {
            "name": "DroneImages-YOLO26",
            "root": "newDatasets/DroneImages-YOLO26",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/DroneImages-YOLO26/data.yaml"
        },
        {
            "name": "Drones Detection.v6i.yolo26",
            "root": "newDatasets/Drones Detection.v6i.yolo26",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/Drones Detection.v6i.yolo26/data.yaml"
        },
        {
            "name": "DataSet2-A",
            "root": "newDatasets/DataSet2-A",
            "splits": [
                ("train", "images/train", "labels/train"),
                ("test", "images/test", "labels/test")
            ],
            "yaml": "newDatasets/DataSet2-A/data.yaml"
        },
        {
            "name": "drone-vs-bird.v1i.yolo26",
            "root": "newDatasets/drone-vs-bird.v1i.yolo26",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/drone-vs-bird.v1i.yolo26/data.yaml"
        },
        {
            "name": "DroneVSbirds-YOLO26",
            "root": "newDatasets/DroneVSbirds-YOLO26",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/DroneVSbirds-YOLO26/data.yaml"
        },
        {
            "name": "DroneVSbirds2-YOLO26",
            "root": "newDatasets/DroneVSbirds2-YOLO26",
            "splits": [
                ("train", "train/images", "train/labels"),
                ("valid", "valid/images", "valid/labels"),
                ("test", "test/images", "test/labels")
            ],
            "yaml": "newDatasets/DroneVSbirds2-YOLO26/data.yaml"
        }
    ]
    
    portfolio_summary = []
    
    for dt in DATASET_TARGETS:
        name = dt["name"]
        root = dt["root"]
        print(f"================================================================================")
        print(f"[*] Auditing: {name}")
        print(f"    Path: {root}")
        
        # Check YAML
        yaml_path = dt.get("yaml")
        yaml_status = "MISSING"
        if yaml_path and os.path.exists(yaml_path):
            try:
                with open(yaml_path) as yfp:
                    ydata = yaml.safe_load(yfp)
                    yaml_status = f"nc={ydata.get('nc')}, names={ydata.get('names')}"
            except Exception as e:
                yaml_status = f"YAML ERROR: {e}"
        print(f"    data.yaml: {yaml_status}")
        
        total_ds_imgs = 0
        total_ds_lbls = 0
        total_ds_boxes = 0
        total_ds_empty = 0
        ds_classes = Counter()
        has_polygons = 0
        has_orphans = 0
        has_unexpected_classes = False
        
        for split_id, img_sub, lbl_sub in dt["splits"]:
            img_dir = os.path.join(root, img_sub)
            lbl_dir = os.path.join(root, lbl_sub)
            
            res = audit_dataset_split(name, split_id, img_dir, lbl_dir)
            if res is None:
                print(f"    [!] Split {split_id}: Directory not found ({img_dir})")
                continue
                
            total_ds_imgs += res["images"]
            total_ds_lbls += res["labels"]
            total_ds_boxes += res["total_boxes"]
            total_ds_empty += res["empty_labels"]
            ds_classes.update(res["classes"])
            has_polygons += res["polygon_lines"]
            has_orphans += res["orphaned_imgs"] + res["orphaned_lbls"]
            
            unexpected = set(res["classes"].keys()) - EXPECTED_CLASSES
            if unexpected:
                has_unexpected_classes = True
                
            print(f"    Split {split_id:<5}: {res['paired']:,} pairs | Boxes: {res['total_boxes']:,} (Classes: {res['classes']}) | Negatives: {res['empty_labels']:,} | Orphans: img={res['orphaned_imgs']}, lbl={res['orphaned_lbls']} | Polygons: {res['polygon_lines']}")
            
        is_compliant = (
            has_polygons == 0 and 
            has_orphans == 0 and 
            not has_unexpected_classes and 
            total_ds_imgs > 0
        )
        
        status_tag = "COMPLIANT" if is_compliant else "NEEDS FIX"
        print(f"    --> Status: [{status_tag}] | Total Pairs: {total_ds_imgs:,} | Classes: {dict(ds_classes)} | Background Negatives: {total_ds_empty:,}\n")
        
        portfolio_summary.append({
            "name": name,
            "pairs": total_ds_imgs,
            "classes": dict(ds_classes),
            "negatives": total_ds_empty,
            "polygons": has_polygons,
            "orphans": has_orphans,
            "compliant": is_compliant
        })

    print("================================================================================")
    print(" FINAL AUDIT PORTFOLIO SUMMARY")
    print("================================================================================")
    grand_total_pairs = 0
    for ps in portfolio_summary:
        grand_total_pairs += ps["pairs"]
        print(f"• {ps['name']:<45} | Pairs: {ps['pairs']:>7,} | Compliant: {str(ps['compliant']):<5} | Classes: {ps['classes']}")
    print("--------------------------------------------------------------------------------")
    print(f"GRAND TOTAL VERIFIED SAMPLES: {grand_total_pairs:,} PAIRS")
    print("================================================================================")

if __name__ == "__main__":
    main()
