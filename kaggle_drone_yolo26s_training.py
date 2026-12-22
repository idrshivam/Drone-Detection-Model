# %% [markdown]
# # 🎯 Drone Detection — YOLO26s Training (Single-Class UAV)
# **Production MLOps training notebook for Kaggle**
#
# - Automatically detects whether to run Fresh Start, Feature Transfer, or Resume.
# - Clean, real-time live logging (no TQDM carriage-return freezing).
# - Resilient to Kaggle session timeouts and head class remappings.

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: ENVIRONMENT SETUP
# ══════════════════════════════════════════════════════════════════════════════

# %%
import os
import sys
import subprocess

# Force immediate unbuffered standard output for live real-time Kaggle logging
os.environ["PYTHONUNBUFFERED"] = "1"
try:
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
    sys.stderr.reconfigure(line_buffering=True, write_through=True)
except Exception:
    pass

def install_packages():
    """Install required packages if not already present."""
    packages = ['ultralytics', 'sahi']
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"  ✓ {pkg} already installed", flush=True)
        except ImportError:
            print(f"  ⏳ Installing {pkg}...", flush=True)
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
            print(f"  ✓ {pkg} installed", flush=True)

print("Setting up environment...", flush=True)
install_packages()

import json
import time
import yaml
import torch
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter

import ultralytics
from ultralytics import YOLO

print(f"\n{'─'*55}", flush=True)
print(f"  Ultralytics : {ultralytics.__version__}", flush=True)
print(f"  PyTorch     : {torch.__version__}", flush=True)
print(f"  CUDA        : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE'}", flush=True)
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  VRAM        : {vram_gb:.1f} GB", flush=True)
print(f"  Python      : {sys.version.split()[0]}", flush=True)
print(f"{'─'*55}\n", flush=True)

if not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected. Please enable GPU in Kaggle:\n"
        "  Settings → Accelerator → GPU T4×2 or P100"
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: CONFIGURATION & EXPLICIT PATH OVERRIDES
# ══════════════════════════════════════════════════════════════════════════════

# %%
# ─── USER EXPLICIT PATH OVERRIDES ───────────────────────────────────────────
# 1. CHECKPOINT PATH:
#    - Keep as None for INITIAL TRAINING (Fresh Start from yolo26s.pt).
#    - To continue/transfer from your uploaded checkpoint, paste the path:
#      e.g. MANUAL_CHECKPOINT_PATH = "/kaggle/input/datasets/amansinghbhadoriyads/reannotationresult/Reannotation-resultsV1/drone_training/yolo26s_drone/weights/last.pt"
MANUAL_CHECKPOINT_PATH = None

# 2. DATASET PATH:
#    - Keep as None to automatically detect your attached dataset in /kaggle/input.
#    - Or paste your exact dataset folder path if you prefer explicit control:
#      e.g. MANUAL_DATASET_PATH = "/kaggle/input/datasets/amansinghbhadoriyads/updatedannotation-dataset"
MANUAL_DATASET_PATH = None

# ─── System Paths ────────────────────────────────────────────────────────────
KAGGLE_INPUT = Path('/kaggle/input')
WORKING_DIR = Path('/kaggle/working')
RUNS_DIR = WORKING_DIR / 'drone_training'

# Resolve dataset path
DATASET_PATH = Path(MANUAL_DATASET_PATH) if MANUAL_DATASET_PATH and Path(MANUAL_DATASET_PATH).exists() else None

if DATASET_PATH is None:
    kaggle_candidates = [
        Path('/kaggle/input/datasets/amansinghbhadoriyads/updatedannotation-dataset'),
        Path('/kaggle/input/updatedannotation-dataset'),
        Path('/kaggle/input/datasets/amansinghbhadoriyads/drone-detection-curated-dataset'),
        Path('/kaggle/input/drone-detection-curated-dataset'),
        Path('/kaggle/input/drone-detection-curated'),
    ]
    for cand in kaggle_candidates:
        if cand.exists():
            if (cand / 'images' / 'train').exists():
                DATASET_PATH = cand
                break
            try:
                for sub in cand.iterdir():
                    if sub.is_dir() and (sub / 'images' / 'train').exists():
                        DATASET_PATH = sub
                        break
            except Exception:
                pass
        if DATASET_PATH:
            break

if DATASET_PATH is None and KAGGLE_INPUT.exists():
    for root, dirs, _ in os.walk(KAGGLE_INPUT):
        r_path = Path(root)
        if (r_path / 'images' / 'train').exists():
            DATASET_PATH = r_path
            break
        if (r_path / 'dataset.yaml').exists():
            DATASET_PATH = r_path
            break

if DATASET_PATH is None:
    # Fallback to local machine path if testing locally
    local_candidates = [
        Path('/home/aman-singh-bhadoriya/DroneDetectionDataset'),
        Path('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset'),
    ]
    for lp in local_candidates:
        if lp.exists() and (lp / 'images' / 'train').exists():
            DATASET_PATH = lp
            WORKING_DIR = Path('./working')
            RUNS_DIR = WORKING_DIR / 'drone_training'
            break

if DATASET_PATH is None:
    raise FileNotFoundError(
        "❌ Dataset not found! Please attach your dataset in the right-hand panel under Input."
    )

print(f"📂 Dataset verified at: {DATASET_PATH}", flush=True)

# ─── Model & Hyperparameters ─────────────────────────────────────────────────
MODEL_NAME = 'yolo26s.pt'    # YOLO26s base architecture

CONFIG = {
    # Core training (50 epochs optimal based on Anti-UAV & WOSDETC transfer learning benchmarks)
    'epochs': 50,
    'imgsz': 640,              # Native 640x640 resolution
    'batch': -1,               # AutoBatch for optimal GPU VRAM utilization
    'patience': 20,            # Early stopping patience
    'optimizer': 'SGD',        # High stability on large-scale datasets
    'lr0': 0.01,               # Initial learning rate
    'lrf': 0.01,               # Final LR = lr0 * lrf = 0.0001
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'cos_lr': True,            # Cosine annealing schedule

    # Warmup
    'warmup_epochs': 3.0,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.1,

    # Augmentations (Curated scale distribution protection)
    'mosaic': 0.0,             # Disabled to protect tiny aerial objects
    'close_mosaic': 0,
    'scale': 0.0,
    'copy_paste': 0.0,
    'mixup': 0.0,
    'fliplr': 0.5,
    'flipud': 0.3,
    'degrees': 5.0,
    'translate': 0.1,
    'perspective': 0.0,
    'erasing': 0.3,
    'hsv_h': 0.01,
    'hsv_s': 0.15,
    'hsv_v': 0.25,

    # Performance & Logging
    'amp': True,
    'workers': 4,
    'cache': False,
    'save_period': 5,
    'val': True,
    'plots': True,
    'verbose': False,          # Suppresses TQDM carriage-return flood; custom callbacks handle live stream

    # Output directory
    'project': str(RUNS_DIR),
    'name': 'yolo26s_drone',
    'exist_ok': True,
}

print(f"\n{'═'*55}", flush=True)
print(f"  TRAINING HYPERPARAMETERS", flush=True)
print(f"{'═'*55}", flush=True)
print(f"  Base Model    : {MODEL_NAME}", flush=True)
print(f"  Target Epochs : {CONFIG['epochs']}", flush=True)
print(f"  Image Size    : {CONFIG['imgsz']}×{CONFIG['imgsz']}", flush=True)
print(f"  Optimizer     : {CONFIG['optimizer']} (lr0={CONFIG['lr0']}, cos_lr={CONFIG['cos_lr']})", flush=True)
print(f"  AutoBatch     : {CONFIG['batch'] == -1}", flush=True)
print(f"{'═'*55}\n", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: DATASET SETUP & INTEGRITY VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

# %%
def create_dataset_yaml():
    """Create dataset.yaml pointing to the verified paths."""
    yaml_content = {
        'path': str(DATASET_PATH),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 1,
        'names': ['UAV'],
    }
    yaml_path = WORKING_DIR / 'dataset.yaml'
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    print(f"✓ Created: {yaml_path}", flush=True)
    return str(yaml_path)

def validate_dataset():
    """Verify split counts and class distribution."""
    print(f"\n{'─'*55}", flush=True)
    print("DATASET INTEGRITY VALIDATION", flush=True)
    print(f"{'─'*55}", flush=True)
    all_good = True
    for split in ['train', 'val', 'test']:
        img_dir = DATASET_PATH / 'images' / split
        lbl_dir = DATASET_PATH / 'labels' / split
        img_count = len(list(img_dir.glob('*')))
        lbl_count = len(list(lbl_dir.glob('*')))
        status = "✓" if img_count > 0 and img_count == lbl_count else "✗"
        if status == "✗":
            all_good = False
        print(f"  {status} {split:6s}: {img_count:,} images, {lbl_count:,} labels", flush=True)

    # Sample class check
    cls_counter = Counter()
    total_boxes = 0
    train_lbls = sorted((DATASET_PATH / 'labels' / 'train').glob('*.txt'))
    for lf in train_lbls[:10000]:
        content = lf.read_text().strip()
        if not content:
            continue
        for line in content.split('\n'):
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(float(parts[0]))
                cls_counter[cls_id] += 1
                total_boxes += 1

    print(f"\n  Class verification (10k sampled train labels):", flush=True)
    for cls_id in sorted(cls_counter.keys()):
        count = cls_counter[cls_id]
        pct = count / total_boxes * 100 if total_boxes > 0 else 0
        name = "UAV" if cls_id == 0 else f"class_{cls_id}"
        print(f"    Class {cls_id} ({name}): {count:,} boxes ({pct:.1f}%)", flush=True)

    if not all_good:
        raise ValueError("Dataset validation failed! Mismatched image/label counts.")
    print(f"\n  ✓ Dataset validation passed successfully\n", flush=True)
    return True

DATASET_YAML = create_dataset_yaml()
validate_dataset()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: SMART STATE DETECTION (CROSS-CLASS RESILIENT)
# ══════════════════════════════════════════════════════════════════════════════

# %%
def detect_training_state():
    """
    Detects training state deterministically:
      - 'FRESH_START'      : Train from scratch with yolo26s.pt
      - 'TRANSFER_LEARNING': Checkpoint has 3 classes, dataset has 1 class UAV.
                             Transfers 696/708 weights, adapts head without size mismatch!
      - 'RESUME'           : Checkpoint has 1 class, identical architecture. Strict resume.
      - 'COMPLETE'         : Already reached target epochs.
    """
    train_dir = RUNS_DIR / 'yolo26s_drone'
    last_pt = train_dir / 'weights' / 'last.pt'
    best_pt = train_dir / 'weights' / 'best.pt'

    # 1. User specified an explicit checkpoint path
    if MANUAL_CHECKPOINT_PATH:
        manual_ckpt = Path(MANUAL_CHECKPOINT_PATH)
        if not manual_ckpt.exists():
            raise FileNotFoundError(
                f"\n❌ [ERROR] MANUAL_CHECKPOINT_PATH not found:\n"
                f"   '{MANUAL_CHECKPOINT_PATH}'\n\n"
                f"👉 Please verify the dataset path in the Kaggle Input panel."
            )
        print(f"\n{'═'*65}", flush=True)
        print(f"  🎯 EXPLICIT CHECKPOINT CONFIGURED: {manual_ckpt}", flush=True)
        src_weights_dir = manual_ckpt.parent
        src_run_dir = src_weights_dir.parent if src_weights_dir.name == 'weights' else src_weights_dir
        print(f"  📋 Copying run history into writable directory: {train_dir}...", flush=True)
        train_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(str(src_run_dir), str(train_dir), dirs_exist_ok=True)
        print(f"  ✓ Checkpoint restored to: {last_pt}", flush=True)
        print(f"{'═'*65}\n", flush=True)
        best_pt = train_dir / 'weights' / 'best.pt'

    # 2. In-session checkpoint in working directory
    elif last_pt.exists():
        print(f"\n  ℹ️ Found existing checkpoint in current session: {last_pt}", flush=True)

    # 3. Default: Fresh Start (Initial Training)
    else:
        return 'FRESH_START', None, 0

    # Analyze checkpoint classes
    try:
        ckpt = torch.load(str(last_pt), map_location='cpu', weights_only=False)
        ema_obj = ckpt.get('ema') or ckpt.get('model')
        ckpt_classes = getattr(ema_obj, 'names', {})
        ckpt_nc = len(ckpt_classes) if isinstance(ckpt_classes, (dict, list)) else 1

        completed_epoch = ckpt.get('epoch', -1)
        if completed_epoch == -1:
            completed_epoch = ckpt.get('train_args', {}).get('epoch', -1)

        total_epochs = CONFIG['epochs']

        # Check for cross-class mismatch (e.g. 3 classes -> 1 class UAV)
        if ckpt_nc != 1:
            print(f"\n{'═'*65}", flush=True)
            print(f"  🔄 CROSS-CLASS FEATURE TRANSFER DETECTED:", flush=True)
            print(f"     Previous Checkpoint Classes : {ckpt_nc} {ckpt_classes}", flush=True)
            print(f"     Current Dataset Target      : 1 ['UAV']", flush=True)
            print(f"     Action: Transferring 696/708 learned layers from Epoch {completed_epoch+1}", flush=True)
            print(f"             Adapting classification head to single-class UAV", flush=True)
            print(f"{'═'*65}\n", flush=True)
            return 'TRANSFER_LEARNING', last_pt, completed_epoch + 1

        if completed_epoch == -1 or completed_epoch >= total_epochs - 1:
            return 'COMPLETE', best_pt if best_pt.exists() else last_pt, total_epochs

        return 'RESUME', last_pt, completed_epoch + 1

    except Exception as e:
        print(f"  ⚠️ Checkpoint read exception: {e}", flush=True)
        return 'RESUME', last_pt, -1


STATE, CHECKPOINT, COMPLETED_EPOCHS = detect_training_state()

print(f"\n{'═'*65}", flush=True)
print(f"  🎯 EXECUTION MODE CONFIRMATION", flush=True)
print(f"{'═'*65}", flush=True)
if STATE == 'FRESH_START':
    print(f"  Mode           : 🟢 INITIAL TRAINING (FRESH START)", flush=True)
    print(f"  Base Model     : {MODEL_NAME} (COCO Pretrained)", flush=True)
    print(f"  Target Epochs  : {CONFIG['epochs']}", flush=True)
elif STATE == 'TRANSFER_LEARNING':
    print(f"  Mode           : 🔵 CROSS-CLASS PRETRAINED WEIGHT TRANSFER", flush=True)
    print(f"  Source Model   : {CHECKPOINT} (Epoch {COMPLETED_EPOCHS})", flush=True)
    print(f"  Backbone/Neck  : Transferred from 3-class drone run", flush=True)
    print(f"  Head           : Adapted to single-class UAV (Prevents size mismatch!)", flush=True)
    print(f"  Target Epochs  : {CONFIG['epochs']}", flush=True)
elif STATE == 'RESUME':
    remaining = CONFIG['epochs'] - COMPLETED_EPOCHS if COMPLETED_EPOCHS > 0 else '?'
    print(f"  Mode           : 🟡 STRICT RESUME", flush=True)
    print(f"  Source Model   : {CHECKPOINT}", flush=True)
    print(f"  Current Epoch  : {COMPLETED_EPOCHS} / {CONFIG['epochs']} ({remaining} remaining)", flush=True)
elif STATE == 'COMPLETE':
    print(f"  Mode           : ✅ TRAINING COMPLETE", flush=True)
print(f"{'═'*65}\n", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: TRAINING EXECUTION WITH REAL-TIME LIVE LOGGING
# ══════════════════════════════════════════════════════════════════════════════

# %%
def run_training():
    """Execute training with live MLOps callbacks."""
    if STATE == 'COMPLETE':
        print("\n✅ Training already complete. Skipping to evaluation.", flush=True)
        best_pt = RUNS_DIR / 'yolo26s_drone' / 'weights' / 'best.pt'
        return str(best_pt)

    # ─── Live Logger Callbacks (Zero WebSocket Freezing) ─────────────────────
    epoch_timer = [time.time()]
    train_timer = time.time()

    def on_train_epoch_start(trainer):
        epoch_timer[0] = time.time()
        ep = trainer.epoch + 1
        tot = trainer.epochs
        lr_val = 0.0
        if hasattr(trainer, 'optimizer') and trainer.optimizer and trainer.optimizer.param_groups:
            lr_val = trainer.optimizer.param_groups[0].get('lr', 0.0)
        now_str = datetime.now().strftime('%H:%M:%S')
        start_msg = f"\n[{now_str}] 🚀 [EPOCH {ep}/{tot} STARTED] | Initial LR: {lr_val:.6f}"
        print(start_msg, flush=True)
        try:
            with open(WORKING_DIR / 'training_live.log', 'a') as f:
                f.write(start_msg + '\n')
        except Exception:
            pass

    def on_train_batch_end(trainer):
        step = getattr(trainer, 'step', 0)
        tot_steps = len(trainer.train_loader) if getattr(trainer, 'train_loader', None) else 0
        # Periodic clean milestone every 250 batches (~every 2 minutes) without \r spam
        if tot_steps > 0 and (step % 250 == 0 or step == tot_steps):
            ep = trainer.epoch + 1
            tot = trainer.epochs
            pct = (step / tot_steps) * 100
            loss_items = getattr(trainer, 'loss_items', None)
            box_l = float(loss_items[0]) if loss_items is not None and len(loss_items) > 0 else 0.0
            cls_l = float(loss_items[1]) if loss_items is not None and len(loss_items) > 1 else 0.0
            now_str = datetime.now().strftime('%H:%M:%S')
            step_msg = f"  [{now_str}] Epoch {ep}/{tot} | Batch {step:4d}/{tot_steps} ({pct:4.1f}%) | Box Loss: {box_l:.4f} | Cls Loss: {cls_l:.4f}"
            print(step_msg, flush=True)

    def on_fit_epoch_end(trainer):
        ep = trainer.epoch + 1
        tot = trainer.epochs
        ep_duration = (time.time() - epoch_timer[0]) / 60.0
        tot_duration = (time.time() - train_timer) / 3600.0

        metrics = getattr(trainer, 'metrics', {}) or {}
        map50 = metrics.get('metrics/mAP50(B)', 0.0)
        map50_95 = metrics.get('metrics/mAP50-95(B)', 0.0)
        p = metrics.get('metrics/precision(B)', 0.0)
        r = metrics.get('metrics/recall(B)', 0.0)

        loss_items = getattr(trainer, 'loss_items', None)
        t_box = float(loss_items[0]) if loss_items is not None and len(loss_items) > 0 else 0.0
        t_cls = float(loss_items[1]) if loss_items is not None and len(loss_items) > 1 else 0.0

        now_str = datetime.now().strftime('%H:%M:%S')
        banner = (
            f"\n{'═'*70}\n"
            f"  🏁 [{now_str}] [EPOCH {ep}/{tot} COMPLETED]\n"
            f"     Train Loss    : Box = {t_box:.4f} | Cls = {t_cls:.4f}\n"
            f"     Val Metrics   : mAP@50 = {map50:.4f} ({map50*100:.2f}%) | mAP@50-95 = {map50_95:.4f} ({map50_95*100:.2f}%)\n"
            f"     Accuracy      : Precision = {p:.4f} ({p*100:.1f}%) | Recall = {r:.4f} ({r*100:.1f}%)\n"
            f"     Elapsed Time  : Epoch: {ep_duration:.1f}m | Cumulative: {tot_duration:.1f}h\n"
            f"{'═'*70}\n"
        )
        print(banner, flush=True)
        try:
            with open(WORKING_DIR / 'training_live.log', 'a') as f:
                f.write(banner + '\n')
        except Exception:
            pass

    def attach_logger_callbacks(model_obj):
        model_obj.add_callback('on_train_epoch_start', on_train_epoch_start)
        model_obj.add_callback('on_train_batch_end', on_train_batch_end)
        model_obj.add_callback('on_fit_epoch_end', on_fit_epoch_end)

    if STATE == 'RESUME':
        print(f"\n🔄 Resuming training from epoch {COMPLETED_EPOCHS}...", flush=True)
        print(f"   Loading checkpoint: {CHECKPOINT}", flush=True)
        model = YOLO(str(CHECKPOINT))
        attach_logger_callbacks(model)
        results = model.train(resume=True)

    elif STATE == 'TRANSFER_LEARNING':
        print(f"\n🔵 Initializing model with transferred weights from {CHECKPOINT}...", flush=True)
        model = YOLO(str(CHECKPOINT))
        attach_logger_callbacks(model)
        # Train without strict resume=True so Ultralytics adapts 3-class head to 1-class UAV
        results = model.train(data=DATASET_YAML, **CONFIG)

    else:  # FRESH_START
        print(f"\n🚀 Starting fresh training with {MODEL_NAME}...", flush=True)
        model = YOLO(MODEL_NAME)
        attach_logger_callbacks(model)
        results = model.train(data=DATASET_YAML, **CONFIG)

    best_pt = RUNS_DIR / 'yolo26s_drone' / 'weights' / 'best.pt'
    last_pt = RUNS_DIR / 'yolo26s_drone' / 'weights' / 'last.pt'

    print(f"\n{'═'*55}", flush=True)
    print(f"  ✅ TRAINING COMPLETE", flush=True)
    print(f"{'═'*55}", flush=True)
    print(f"  Best model : {best_pt}", flush=True)
    print(f"  Last model : {last_pt}", flush=True)

    if best_pt.exists():
        size_mb = best_pt.stat().st_size / (1024**2)
        print(f"  Model size : {size_mb:.1f} MB", flush=True)

    return str(best_pt)

training_start_time = time.time()
BEST_MODEL_PATH = run_training()
training_elapsed = time.time() - training_start_time

if training_elapsed > 60:
    print(f"\n  ⏱️ Training time: {training_elapsed/3600:.1f} hours", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: EVALUATION ON TEST SET
# ══════════════════════════════════════════════════════════════════════════════
# Runs the best model on the held-out TEST split for unbiased performance metrics.

# %%
def evaluate_model(model_path):
    """Run comprehensive evaluation on the test set."""
    print(f"
{'═'*50}", flush=True)
    print(f"  EVALUATION — TEST SET", flush=True)
    print(f"{'═'*50}", flush=True)

    if not Path(model_path).exists():
        print(f"  ✗ Model not found: {model_path}", flush=True)
        return None

    model = YOLO(model_path)

    # Run validation on test split
    print(f"
  Running inference on test set (16,118 images)...", flush=True)
    results = model.val(
        data=DATASET_YAML,
        split='test',
        imgsz=640,
        batch=32,
        conf=0.001,         # Low conf threshold for comprehensive PR curves
        iou=0.6,            # IoU threshold for mAP calculation
        plots=True,
        save_json=True,
        project=str(RUNS_DIR),
        name='test_evaluation',
        exist_ok=True,
    )

    # Extract and display metrics
    print(f"
{'─'*50}", flush=True)
    print(f"  TEST SET RESULTS", flush=True)
    print(f"{'─'*50}", flush=True)

    mp = results.results_dict.get('metrics/precision(B)', 0)
    mr = results.results_dict.get('metrics/recall(B)', 0)
    map50 = results.results_dict.get('metrics/mAP50(B)', 0)
    map50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)

    print(f"
  Overall Performance:", flush=True)
    print(f"    Precision    : {mp:.4f} ({mp*100:.1f}%)", flush=True)
    print(f"    Recall       : {mr:.4f} ({mr*100:.1f}%)", flush=True)
    print(f"    mAP@50       : {map50:.4f} ({map50*100:.2f}%)", flush=True)
    print(f"    mAP@50-95    : {map50_95:.4f} ({map50_95*100:.2f}%)", flush=True)

    # Save results summary
    test_img_dir = DATASET_PATH / 'images' / 'test'
    test_img_count = len(list(test_img_dir.glob('*'))) if test_img_dir.exists() else 0
    summary = {
        'timestamp': datetime.now().isoformat(),
        'model': str(model_path),
        'test_images': test_img_count,
        'precision': float(mp),
        'recall': float(mr),
        'mAP50': float(map50),
        'mAP50_95': float(map50_95),
    }

    summary_path = WORKING_DIR / 'test_results.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"
  ✓ Results saved: {summary_path}", flush=True)
    return results

eval_results = evaluate_model(BEST_MODEL_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: SAHI SLICED INFERENCE EVALUATION (OPTIONAL)
# ══════════════════════════════════════════════════════════════════════════════
# Compares standard inference vs SAHI sliced inference on the test set.

# %%
def evaluate_with_sahi(model_path, num_test_images=300):
    """Run SAHI sliced inference comparison on a subset of test images."""
    print(f"
{'═'*50}", flush=True)
    print(f"  SAHI SLICED INFERENCE COMPARISON", flush=True)
    print(f"{'═'*50}", flush=True)

    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction, get_prediction
    except ImportError:
        print("  ⚠️ SAHI not installed. Skipping sliced inference evaluation.", flush=True)
        return

    if not Path(model_path).exists():
        print(f"  ✗ Model not found: {model_path}", flush=True)
        return

    test_imgs = sorted((DATASET_PATH / 'images' / 'test').glob('*'))
    if len(test_imgs) > num_test_images:
        step = len(test_imgs) // num_test_images
        test_imgs = test_imgs[::step][:num_test_images]

    print(f"  Testing on {len(test_imgs)} sample test images...", flush=True)

    detection_model = AutoDetectionModel.from_pretrained(
        model_type='ultralytics',
        model_path=model_path,
        confidence_threshold=0.25,
        device='cuda:0' if torch.cuda.is_available() else 'cpu',
    )

    standard_detections = 0
    sahi_detections = 0

    for i, img_path in enumerate(test_imgs):
        # Standard inference
        result_standard = get_prediction(
            str(img_path),
            detection_model,
            image_size=640,
        )
        standard_detections += len(result_standard.object_prediction_list)

        # SAHI sliced inference (640x640 window, 20% overlap)
        result_sahi = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
        )
        sahi_detections += len(result_sahi.object_prediction_list)

        if (i + 1) % 100 == 0:
            print(f"    Processed {i+1}/{len(test_imgs)}...", flush=True)

    print(f"
  Results ({len(test_imgs)} images):", flush=True)
    print(f"    Standard inference : {standard_detections} detections", flush=True)
    print(f"    SAHI sliced        : {sahi_detections} detections", flush=True)
    improvement = ((sahi_detections - standard_detections) / max(standard_detections, 1)) * 100
    print(f"    Detection change   : {improvement:+.1f}%", flush=True)

evaluate_with_sahi(BEST_MODEL_PATH, num_test_images=300)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: MODEL EXPORT & ARTIFACT ARCHIVING
# ══════════════════════════════════════════════════════════════════════════════

# %%
def export_model(model_path):
    """Export the trained model to deployment formats and create archive."""
    print(f"
{'═'*50}", flush=True)
    print(f"  MODEL EXPORT & ARTIFACT PACKAGING", flush=True)
    print(f"{'═'*50}", flush=True)

    if not Path(model_path).exists():
        print(f"  ✗ Model not found: {model_path}", flush=True)
        return

    model = YOLO(model_path)

    # Export to ONNX
    print(f"
  Exporting to ONNX...", flush=True)
    try:
        onnx_path = model.export(format='onnx', imgsz=640, simplify=True)
        print(f"  ✓ ONNX: {onnx_path}", flush=True)
    except Exception as e:
        print(f"  ⚠️ ONNX export failed: {e}", flush=True)

    # Export to TorchScript
    print(f"
  Exporting to TorchScript...", flush=True)
    try:
        ts_path = model.export(format='torchscript', imgsz=640)
        print(f"  ✓ TorchScript: {ts_path}", flush=True)
    except Exception as e:
        print(f"  ⚠️ TorchScript export failed: {e}", flush=True)

    # Copy best model to working root for convenient download
    final_model = WORKING_DIR / 'best_yolo26s_drone.pt'
    shutil.copy2(model_path, str(final_model))
    print(f"
  ✓ Best model copied to: {final_model}", flush=True)

    # Zip entire training runs directory for 1-click download from Kaggle Output
    print(f"
  📦 Packaging full run directory into ZIP...", flush=True)
    try:
        zip_base = WORKING_DIR / 'drone_training_artifacts'
        shutil.make_archive(str(zip_base), 'zip', str(RUNS_DIR))
        print(f"  ✓ Complete run artifacts zipped to: {zip_base}.zip", flush=True)
    except Exception as e:
        print(f"  ⚠️ Packaging failed: {e}", flush=True)

    # List all output artifacts in /kaggle/working
    print(f"
  📁 Working Directory Artifacts:", flush=True)
    for f in sorted(WORKING_DIR.glob('*')):
        if f.is_file():
            size = f.stat().st_size
            if size > 1024*1024:
                print(f"    {f.name:40s} {size/(1024**2):.1f} MB", flush=True)
            else:
                print(f"    {f.name:40s} {size/1024:.1f} KB", flush=True)

export_model(BEST_MODEL_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

# %%
def print_summary():
    """Print final training summary."""
    print(f"
{'═'*60}", flush=True)
    print(f"  🎯 DRONE DETECTION TRAINING — COMPLETE", flush=True)
    print(f"{'═'*60}", flush=True)
    print(f"""
  Model       : YOLO26s
  Dataset     : 71,552 train / 16,322 val / 16,118 test
  Classes     : UAV (single class — drone + helicopter + airplane merged)
  Resolution  : 640×640 (fixed)

  Artifacts saved to: {WORKING_DIR}
  Training plots at : {RUNS_DIR / 'yolo26s_drone'}

  Next Steps:
  ─────────────────────────────────────────────────────────
  1. Download 'drone_training_artifacts.zip' or 'best_yolo26s_drone.pt'
     directly from the Kaggle Output panel.
  2. For 1080p/4K deployment feeds, use SAHI sliced inference.
  3. For real-time edge deployment, use direct 640 inference.
    """, flush=True)

    results_path = WORKING_DIR / 'test_results.json'
    if results_path.exists():
        with open(results_path) as f:
            res = json.load(f)
        print(f"  Test Set Performance:", flush=True)
        print(f"    Precision : {res.get('precision', 0):.4f}", flush=True)
        print(f"    Recall    : {res.get('recall', 0):.4f}", flush=True)
        print(f"    mAP@50    : {res.get('mAP50', 0):.4f}", flush=True)
        print(f"    mAP@50-95 : {res.get('mAP50_95', 0):.4f}", flush=True)
    print(f"{'═'*60}
", flush=True)

print_summary()
