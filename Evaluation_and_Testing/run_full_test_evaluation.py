#!/usr/bin/env python3
"""
Full Test Images and Video Comprehensive Evaluation Suite
Evaluates:
1. All 66 Test Images across YOLO26s Candidate, Aradhana IDR, and Utkarsh IDR.
2. droneVideo.mp4 across 858 frames (tracking persistence, confidence telemetry, keyframes).
3. Produces high-resolution contact sheets and comparison plots for publication-grade PDF report.
"""

import os
import sys
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# Output paths
BASE_DIR = Path("/home/aman-singh-bhadoriya/DroneDetectionDataset")
TEST_DIR = BASE_DIR / "Test Images"
OUT_DIR = BASE_DIR / "test_eval_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR = OUT_DIR / "annotated"
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FIGS = BASE_DIR / "report_figures"
REPORT_FIGS.mkdir(parents=True, exist_ok=True)

# Models
MODELS = {
    'ours': {
        'name': 'YOLO26s Candidate (Our Model)',
        'path': BASE_DIR / "Reannotation-resultsV1/drone_training/yolo26s_drone/weights/best.pt",
        'color': (0, 200, 255) # Yellow/Gold BGR
    },
    'aradhana': {
        'name': 'Aradhana IDR (Merged Finetune)',
        'path': Path("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/ARADHANA@IDR/Finetune_Dataset/Merged_Dataset_Finetune/weights/best.pt"),
        'color': (255, 128, 0) # Cyan/Blue BGR
    },
    'utkarsh': {
        'name': 'Utkarsh IDR (RGB Finetune)',
        'path': Path("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Utkarsh IDR/Combined_Drone_Dataset/runs/runs/RGB_COMBINED_FINETUNE_V1-3/weights/best.pt"),
        'color': (100, 100, 255) # Light Red BGR
    }
}

print("[+] Loading YOLO models...")
loaded_models = {}
for k, v in MODELS.items():
    if v['path'].exists():
        loaded_models[k] = YOLO(str(v['path']))
        print(f"  Loaded {k}: {v['name']}")
    else:
        print(f"  [-] Warning: {v['path']} not found!")

# -------------------------------------------------------------
# Part 1: Evaluate 66 Test Images
# -------------------------------------------------------------
print("\n[+] Evaluating all 66 test images...")
all_imgs = sorted([f for f in TEST_DIR.rglob('*') if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']])
print(f"Found {len(all_imgs)} images.")

def categorize_image(p: Path):
    name = p.name.lower()
    rel = str(p.relative_to(TEST_DIR)).lower()
    if "complexbg" in rel:
        return "Complex Background Clutter"
    elif "bird" in name or "singlebird" in name:
        return "Avian Confuser / Bird Discrimination"
    elif "helicopter" in name or "h80" in name:
        return "Rotary-Wing (Helicopter)"
    elif "airplane" in name:
        return "Fixed-Wing (Airplane)"
    elif "collision" in name:
        return "Air-to-Air Collision Avoidance"
    elif "swarm" in name or "img10" in name or "img11" in name or "img12" in name or "img13" in name:
        return "Multi-UAV Swarm Formation"
    elif "desert" in name:
        return "Desert Horizon Camouflage"
    else:
        return "Tactical Aerial / Ground Deployment"

results_data = []

for idx, img_path in enumerate(all_imgs):
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    h, w = img.shape[:2]
    cat = categorize_image(img_path)
    rel_name = str(img_path.relative_to(TEST_DIR))
    
    item_res = {
        'id': idx + 1,
        'rel_path': rel_name,
        'filename': img_path.name,
        'category': cat,
        'resolution': f"{w}x{h}",
        'models': {}
    }
    
    # Inference on each model
    ann_img = img.copy()
    for m_key, m_obj in loaded_models.items():
        res = m_obj.predict(img, conf=0.25, verbose=False)[0]
        boxes = res.boxes
        dets = []
        if len(boxes) > 0:
            for b in boxes:
                cls_id = int(b.cls[0])
                cls_name = res.names.get(cls_id, "uav")
                conf = float(b.conf[0])
                xyxy = [round(x, 1) for x in b.xyxy[0].tolist()]
                dets.append({'cls': cls_name, 'conf': round(conf, 3), 'bbox': xyxy})
        item_res['models'][m_key] = {
            'count': len(dets),
            'detections': dets,
            'max_conf': round(max([d['conf'] for d in dets]), 3) if dets else 0.0,
            'mean_conf': round(sum([d['conf'] for d in dets]) / len(dets), 3) if dets else 0.0
        }
        
        # Annotate candidate model detections on image
        if m_key == 'ours' and dets:
            for d in dets:
                box = [int(v) for v in d['bbox']]
                cv2.rectangle(ann_img, (box[0], box[1]), (box[2], box[3]), (0, 255, 128), 2)
                cv2.putText(ann_img, f"UAV {d['conf']:.2f}", (box[0], max(15, box[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 1, cv2.LINE_AA)
                            
    # Save annotated image
    save_name = f"test_{idx+1:02d}_{img_path.stem}.jpg"
    cv2.imwrite(str(ANNOTATED_DIR / save_name), ann_img)
    item_res['annotated_path'] = str(ANNOTATED_DIR / save_name)
    results_data.append(item_res)

with open(OUT_DIR / "per_image_results.json", "w") as f:
    json.dump(results_data, f, indent=2)
print(f"[+] Saved per_image_results.json with {len(results_data)} entries.")

# -------------------------------------------------------------
# Part 2: Evaluate droneVideo.mp4
# -------------------------------------------------------------
video_path = TEST_DIR / "Video" / "droneVideo.mp4"
print(f"\n[+] Evaluating Video: {video_path}")

cap = cv2.VideoCapture(str(video_path))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration_s = total_frames / fps if fps > 0 else 0

print(f"Video Info: {vw}x{vh}, {total_frames} frames, {fps:.1f} fps, {duration_s:.1f}s")

# Sample every 3 frames for smooth temporal curve
sample_step = 3
frames_sampled = []
video_timeline = {k: {'frames': [], 'confs': [], 'detected': 0} for k in loaded_models}

keyframe_indices = [60, 210, 360, 510, 660, 810]
keyframes_data = {kf: {} for kf in keyframe_indices}

f_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    if f_idx % sample_step == 0:
        frames_sampled.append(f_idx)
        for m_key, m_obj in loaded_models.items():
            r = m_obj.predict(frame, conf=0.25, verbose=False)[0]
            if len(r.boxes) > 0:
                conf = float(r.boxes.conf[0])
                video_timeline[m_key]['frames'].append(f_idx)
                video_timeline[m_key]['confs'].append(conf)
                video_timeline[m_key]['detected'] += 1
            else:
                video_timeline[m_key]['confs'].append(0.0)
                
    if f_idx in keyframe_indices:
        keyframes_data[f_idx]['raw'] = frame.copy()
        for m_key, m_obj in loaded_models.items():
            r = m_obj.predict(frame, conf=0.25, verbose=False)[0]
            kf_annot = frame.copy()
            if len(r.boxes) > 0:
                for b in r.boxes:
                    bb = [int(v) for v in b.xyxy[0].tolist()]
                    cf = float(b.conf[0])
                    col = MODELS[m_key]['color']
                    cv2.rectangle(kf_annot, (bb[0], bb[1]), (bb[2], bb[3]), col, 2)
                    cv2.putText(kf_annot, f"UAV {cf:.2f}", (bb[0], max(18, bb[1]-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            keyframes_data[f_idx][m_key] = kf_annot

    f_idx += 1

cap.release()

# Video metrics summary
video_summary = {}
total_eval_frames = len(frames_sampled)
for m_key in loaded_models:
    det_count = video_timeline[m_key]['detected']
    det_rate = (det_count / total_eval_frames) * 100
    valid_confs = [c for c in video_timeline[m_key]['confs'] if c > 0]
    mean_conf = np.mean(valid_confs) if valid_confs else 0.0
    video_summary[m_key] = {
        'name': MODELS[m_key]['name'],
        'detected_frames': det_count,
        'total_sampled_frames': total_eval_frames,
        'detection_rate_pct': round(det_rate, 1),
        'mean_confidence': round(float(mean_conf), 3)
    }

print("\n--- Video Evaluation Summary ---")
for k, v in video_summary.items():
    print(f"  {v['name']}: {v['detected_frames']}/{v['total_sampled_frames']} frames ({v['detection_rate_pct']}%), Mean Conf: {v['mean_confidence']:.3f}")

with open(OUT_DIR / "video_evaluation_summary.json", "w") as f:
    json.dump(video_summary, f, indent=2)

# -------------------------------------------------------------
# Part 3: Generate Video Telemetry Plot
# -------------------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, dpi=300)

time_seconds = np.array(frames_sampled) / fps

# Subplot 1: Confidence over time
ax1.plot(time_seconds, video_timeline['ours']['confs'], label='YOLO26s Candidate (Our Model)', color='#009688', lw=2.0)
ax1.plot(time_seconds, video_timeline['aradhana']['confs'], label='Aradhana IDR (Merged Finetune)', color='#FF7043', lw=1.5, alpha=0.85)
ax1.plot(time_seconds, video_timeline['utkarsh']['confs'], label='Utkarsh IDR (RGB Finetune)', color='#5C6BC0', lw=1.2, ls='--', alpha=0.7)
ax1.axhline(0.25, color='gray', linestyle=':', label='Detection Threshold (0.25)')
ax1.set_ylabel('Detection Confidence', fontsize=10, fontweight='bold', color='#1A2B49')
ax1.set_ylim(-0.05, 1.05)
ax1.set_title('In-Flight Seeker Target Lock Stability & Confidence Profile (droneVideo.mp4 · 28.6s)', fontsize=11, fontweight='bold', color='#1A2B49', pad=8)
ax1.legend(loc='upper right', frameon=True, fontsize=8)
ax1.grid(True, linestyle='--', alpha=0.5)

# Subplot 2: Cumulative Detection Contact
cum_ours = np.cumsum([1 if c > 0.25 else 0 for c in video_timeline['ours']['confs']])
cum_ara = np.cumsum([1 if c > 0.25 else 0 for c in video_timeline['aradhana']['confs']])
cum_utk = np.cumsum([1 if c > 0.25 else 0 for c in video_timeline['utkarsh']['confs']])

ax2.plot(time_seconds, cum_ours, label='YOLO26s Candidate Lock Accumulation', color='#009688', lw=2.0)
ax2.plot(time_seconds, cum_ara, label='Aradhana IDR Lock Accumulation', color='#FF7043', lw=1.5)
ax2.plot(time_seconds, cum_utk, label='Utkarsh IDR Lock Accumulation', color='#5C6BC0', lw=1.2, ls='--')
ax2.set_xlabel('Flight Video Elapsed Time (Seconds)', fontsize=10, fontweight='bold', color='#1A2B49')
ax2.set_ylabel('Total Track Frames Locked', fontsize=10, fontweight='bold', color='#1A2B49')
ax2.legend(loc='lower right', frameon=True, fontsize=8)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
telemetry_path = REPORT_FIGS / "video_tracking_telemetry.png"
plt.savefig(str(telemetry_path), bbox_inches='tight', dpi=300)
plt.close()
print(f"[+] Saved {telemetry_path}")

# -------------------------------------------------------------
# Part 4: Generate 6-Keyframe Multi-Model Filmstrip
# -------------------------------------------------------------
# 3 rows (Models) x 6 columns (Keyframes)
fig, axes = plt.subplots(3, 6, figsize=(14, 6.8), dpi=300)
models_order = [('ours', 'YOLO26s Candidate'), ('aradhana', 'Aradhana IDR'), ('utkarsh', 'Utkarsh IDR')]

for r_idx, (m_key, m_title) in enumerate(models_order):
    for c_idx, kf in enumerate(keyframe_indices):
        ax = axes[r_idx, c_idx]
        img_bgr = keyframes_data[kf][m_key]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        t_sec = kf / fps
        if r_idx == 0:
            ax.set_title(f"T = {t_sec:.1f}s\n(Frame {kf})", fontsize=8.5, fontweight='bold', color='#1A2B49', pad=4)
        if c_idx == 0:
            ax.set_ylabel(m_title, fontsize=8.5, fontweight='bold', color='#1A2B49', labelpad=4)

plt.suptitle('Multi-Model Video Tracking Filmstrip (droneVideo.mp4 · 6-Keyframe Sequential Progression)',
             fontsize=12, fontweight='bold', color='#1A2B49', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
filmstrip_path = REPORT_FIGS / "video_keyframe_filmstrip.png"
plt.savefig(str(filmstrip_path), bbox_inches='tight', dpi=300)
plt.close()
print(f"[+] Saved {filmstrip_path}")

# -------------------------------------------------------------
# Part 5: Generate Thematic Contact Sheets for ALL 66 Images
# -------------------------------------------------------------
# Group images into 4 thematic panels of 12-18 images each
categories_list = [
    ("Tactical_UAVs_and_Swarms", ["Multi-UAV Swarm Formation", "Desert Horizon Camouflage", "Tactical Aerial / Ground Deployment"]),
    ("Air_to_Air_and_Aerospace", ["Air-to-Air Collision Avoidance", "Rotary-Wing (Helicopter)", "Fixed-Wing (Airplane)"]),
    ("Avian_Discrimination", ["Avian Confuser / Bird Discrimination"]),
    ("Complex_Terrain_and_Clutter", ["Complex Background Clutter"])
]

for cat_slug, cat_names in categories_list:
    matched = [item for item in results_data if item['category'] in cat_names]
    if not matched:
        continue
    
    n = len(matched)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 2.8), dpi=300)
    axes_flat = axes.flatten() if rows * cols > 1 else [axes]
    
    for i, item in enumerate(matched):
        ax = axes_flat[i]
        im = cv2.imread(item['annotated_path'])
        if im is not None:
            im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            ax.imshow(im_rgb)
        
        # Caption with test result
        ours_cnt = item['models']['ours']['count']
        ours_max = item['models']['ours']['max_conf']
        ara_cnt = item['models']['aradhana']['count']
        utk_cnt = item['models']['utkarsh']['count']
        
        status_str = f"Ours: {ours_cnt} ({ours_max:.2f}) | Ar: {ara_cnt} | Ut: {utk_cnt}"
        ax.set_title(f"#{item['id']} {item['filename'][:20]}\n{status_str}", fontsize=7.5, color='#1A2B49', pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Border color based on whether detected or clean rejection
        for spine in ax.spines.values():
            spine.set_edgecolor('#009688' if ours_cnt > 0 else '#B0BEC5')
            spine.set_linewidth(1.5 if ours_cnt > 0 else 0.8)
            
    # Turn off unused subplots
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].axis('off')
        
    plt.suptitle(f"Test Suite Visual Audit: {' / '.join(cat_names)} ({n} Test Cases)",
                 fontsize=11, fontweight='bold', color='#1A2B49', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    sheet_path = REPORT_FIGS / f"contact_sheet_{cat_slug}.png"
    plt.savefig(str(sheet_path), bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Saved contact sheet: {sheet_path}")

print("\n[✔] Evaluation complete! All metrics and visuals ready.")
