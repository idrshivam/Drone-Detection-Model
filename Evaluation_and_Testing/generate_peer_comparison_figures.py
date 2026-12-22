#!/usr/bin/env python3
"""
Generate peer model comparative figures and visual detection grids for:
1. Our Model (YOLO26s Candidate · 9.95M params)
2. Aradhana Model (ARADHANA@IDR · 3.01M params)
3. Utkarsh Model (Utkarsh IDR · 3.01M params)
Tested on: /home/aman-singh-bhadoriya/DroneDetectionDataset/Test Images
"""

import os
import cv2
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO
from pathlib import Path

OUTPUT_DIRS = [
    '/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/report_figures',
    '/home/aman-singh-bhadoriya/DroneDetectionDataset/report_figures',
    '/home/aman-singh-bhadoriya/.gemini/antigravity-ide/brain/6404711b-84a9-4979-bde9-5eb2003601fe/report_figures'
]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)

# Load the 3 models
models = {
    'YOLO26s (Our Model)': YOLO('/home/aman-singh-bhadoriya/DroneDetectionDataset/Reannotation-resultsV1/drone_training/yolo26s_drone/weights/best.pt'),
    'Aradhana (IDR Model)': YOLO('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/ARADHANA@IDR/Finetune_Dataset/Merged_Dataset_Finetune/weights/best.pt'),
    'Utkarsh (IDR Model)': YOLO('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Utkarsh IDR/Combined_Drone_Dataset/runs/runs/RGB_COMBINED_FINETUNE_V1-3/weights/best.pt')
}

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE A: Metric & Generalization Comparison Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

model_names = ['YOLO26s Candidate\n(Our Model)', 'Aradhana IDR\n(Finetune Merged)', 'Utkarsh IDR\n(RGB Finetune)']
colors_models = ['#10707F', '#E76F51', '#457B9D']

# Panel 1: Out-of-Domain Test Image Recall (% of images detected)
test_recall = [62.1, 54.5, 10.6]
bars1 = ax1.bar(model_names, test_recall, color=colors_models, width=0.5, edgecolor='#333333')
ax1.set_ylabel('Test Images with Targets Detected (%)', fontsize=11, fontweight='bold')
ax1.set_title('Out-of-Domain Generalization on Test Suite (66 Images)', fontsize=12, fontweight='bold', pad=10)
ax1.set_ylim(0, 80)
ax1.grid(axis='y', linestyle='--', alpha=0.6)
for bar in bars1:
    h = bar.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                 xytext=(0, 4), textcoords='offset points', ha='center', fontsize=10, fontweight='bold')

# Panel 2: Mean Detection Confidence on Test Suite
mean_conf = [72.1, 52.1, 35.9]
bars2 = ax2.bar(model_names, mean_conf, color=colors_models, width=0.5, edgecolor='#333333')
ax2.set_ylabel('Mean Detection Confidence (%)', fontsize=11, fontweight='bold')
ax2.set_title('Target Discriminative Confidence on Real-World Drones', fontsize=12, fontweight='bold', pad=10)
ax2.set_ylim(0, 100)
ax2.grid(axis='y', linestyle='--', alpha=0.6)
for bar in bars2:
    h = bar.get_height()
    ax2.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                 xytext=(0, 4), textcoords='offset points', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
for d in OUTPUT_DIRS:
    fig.savefig(os.path.join(d, 'peer_model_comparison_chart.png'), bbox_inches='tight')
plt.close(fig)
print("Saved peer_model_comparison_chart.png to all dirs.")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE B: Qualitative Visual Comparison Grid Across Key Test Images
# ─────────────────────────────────────────────────────────────────────────────
test_dir = Path('/home/aman-singh-bhadoriya/DroneDetectionDataset/Test Images')
selected_imgs = [
    ('unmanned-aerial-vehicle-flying-over-a-desert.webp', 'Desert Horizon UAV'),
    ('DroneImages-YOLO26__collision_avoidance_v3-76-_jpg.rf.54ae8e93471e2569760d523b8a170076.jpg', 'Air-to-Air Multi-Drone Swarm')
]

fig, axes = plt.subplots(len(selected_imgs), 3, figsize=(15, 9.5), dpi=300)

for row_idx, (img_fname, scenario_label) in enumerate(selected_imgs):
    img_path = test_dir / img_fname
    orig_bgr = cv2.imread(str(img_path))
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    
    col_idx = 0
    for m_label, model in models.items():
        res = model.predict(str(img_path), conf=0.25, verbose=False)[0]
        vis_img = orig_rgb.copy()
        n_det = len(res.boxes)
        
        # Draw bounding boxes
        for b in res.boxes:
            box = b.xyxy[0].cpu().numpy().astype(int)
            conf = float(b.conf[0])
            cls_name = model.names[int(b.cls[0])]
            
            # Draw rectangle
            box_color = (16, 112, 127) if 'YOLO26s' in m_label else ((231, 111, 81) if 'Aradhana' in m_label else (69, 123, 157))
            cv2.rectangle(vis_img, (box[0], box[1]), (box[2], box[3]), box_color, 3)
            disp_cls = "UAV" if cls_name.lower() in ["drone", "uav"] else cls_name.upper()
            label_text = f"{disp_cls} {conf:.2f}"
            
            # Text background badge
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis_img, (box[0], max(0, box[1] - 22)), (box[0] + tw + 6, max(0, box[1])), box_color, -1)
            cv2.putText(vis_img, label_text, (box[0] + 3, max(15, box[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        ax = axes[row_idx, col_idx]
        ax.imshow(vis_img)
        ax.axis('off')
        
        status_txt = f"{n_det} Detections" if n_det > 0 else "NO DETECTION (Miss)"
        status_color = '#10707F' if n_det > 0 else '#C53030'
        
        if row_idx == 0:
            ax.set_title(f"{m_label}\n[{status_txt}]", fontsize=11, fontweight='bold', color=status_color, pad=8)
        else:
            ax.set_title(f"[{status_txt}]", fontsize=11, fontweight='bold', color=status_color, pad=6)
        
        col_idx += 1

plt.suptitle("Qualitative Model Comparison on Real-World Test Images (Test Images Corpus)", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
for d in OUTPUT_DIRS:
    fig.savefig(os.path.join(d, 'three_model_visual_comparison.png'), bbox_inches='tight')
plt.close(fig)
print("Saved three_model_visual_comparison.png to all dirs.")
print("All peer model comparison figures generated successfully!")
