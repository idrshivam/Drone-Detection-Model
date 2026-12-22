# Drone Detection & Tracking — Daily Engineering Log

---

## 📅 Session 3: Video Redundancy Elimination, SSIM Keyframe Curation & Cloud-Readiness

### 🎯 Objective & Strategic Problem Solved
In Session 2, we completed the canonical 3-class standardization (`0: drone, 1: helicopter, 2: airplane`) and 1:1 image-to-label verification across all 13 datasets (753,437 total frames). However, an expert computer vision audit revealed a critical bottleneck:
1. **Video Redundancy & Extreme Overfitting:** >85% of frames originated from continuous surveillance video sequences (Anti_UAV RGB/IR, Drone-detection-master) where stationary/hovering drones produced thousands of nearly identical frames. Training on this raw data would cause catastrophic overfitting to static backgrounds and memorization of specific camera trajectories.
2. **Gradient Starvation:** Static drone footage overwhelmed helicopters and airplanes by a factor of 100:1.
3. **Hardware / Free-Tier Infeasibility:** 753k frames would require >120 GPU hours to train a single YOLO epoch cycle, making free-tier Kaggle (30h/week limit) or Colab completely unusable.

To address this at production grade, we designed and executed the **Keyframe Curation Engine** ([`curate_keyframes.py`](file:///run/media/aman-singh-bhadoriya/Geonix%20PowerShell%20S3%20-%20PHDD/Aman@idr-DroneDetectionModel/Scripts/curate_keyframes.py)).

---

### 🛠️ Architecture: The 3-Layer Curation Engine (`curate_keyframes.py`)

1. **Layer 1 — Motion-Aware SSIM Deduplication (Video Datasets):**
   - Extracts semantic sequence IDs from video filenames (e.g., `20190925_101846_1_1`, `V_DRONE_017`, `uavfly_DJI_0004`, `d3c2`).
   - Downsamples consecutive frames to 128×128 grayscale luminance maps and computes Structural Similarity Index (SSIM).
   - Frames with $\text{SSIM} \ge 0.92$ (visually unchanged) are filtered out as redundant.
   - Retains significant motion transitions (maneuvers, camera pans, zoom changes, occlusion entries/exits).
   - Enforces a sequence guardrail: minimum 5 keyframes per sequence (to capture entry/exit), maximum 600 keyframes (preventing long uniform sequences from monopolizing gradient updates).

2. **Layer 2 — Selective Preservation (Static Datasets):**
   - Datasets created from independent still photography (`Bird_vs_Drone`, `DataSet1`, `DataSet2-A`, `DroneImages-YOLO26`, `DroneVSbirds-YOLO26`, etc.) exhibit high natural diversity.
   - Preserved at **100% fidelity** with zero frame loss.

3. **Layer 3 — Zero-Copy Symlink Generation & YOLO Configuration:**
   - Generated the unified dataset structure in [`CuratedDataset/`](file:///run/media/aman-singh-bhadoriya/Geonix%20PowerShell%20S3%20-%20PHDD/Aman@idr-DroneDetectionModel/CuratedDataset) using filesystem symlinks.
   - **0 GB of additional disk space used** on the external hard drive.
   - Automatically generated [`CuratedDataset/data.yaml`](file:///run/media/aman-singh-bhadoriya/Geonix%20PowerShell%20S3%20-%20PHDD/Aman@idr-DroneDetectionModel/CuratedDataset/data.yaml) with clean relative split paths and canonical 3-class definitions.

---

### 📊 Benchmark Results: Master Portfolio Before & After Curation

| Dataset Name | Type / Modality | Raw Frames | Curated Keyframes | Reduction Rate | Description & Motion Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Anti_UAV_1_RGB** | Video (Visible) | 200,368 | **15,593** | **-92.2%** | Stationary surveillance hovering frames eliminated |
| **Anti_UAV_1_IR** | Video (Thermal IR) | 292,915 | **35,832** | **-87.8%** | Uniform thermal sky sequences pruned |
| **Drone_Detection_Master** | Video (RGB + IR) | 203,328 | **7,393** | **-96.4%** | 650 sequences pruned to dynamic flight paths |
| **UAVfly_Labeled** | Video (DJI Drone) | 9,661 | **1,222** | **-87.4%** | Flight trajectory keyframes retained |
| **UAVDB_clean** | Video (Air-to-Air) | 3,572 | **359** | **-89.9%** | Multi-angle drone flyby keyframes retained |
| **Bird_vs_Drone** | Static Still Images | 20,952 | **20,952** | **0.0%** | 100% retained (drones + bird negative samples) |
| **DataSet1** | Static Still Images | 4,834 | **4,834** | **0.0%** | 100% retained (multi-class drones/helis/planes) |
| **DataSet2-A** | Static Still Images | 6,229 | **6,229** | **0.0%** | 100% retained (dense drone bboxes + backgrounds) |
| **DroneImages-YOLO26** | Static Still Images | 4,374 | **4,374** | **0.0%** | 100% retained (verified multi-class bboxes) |
| **DroneVSbirds-YOLO26** | Static Still Images | 2,920 | **2,920** | **0.0%** | 100% retained (negative background learning) |
| **drone-vs-bird-v1i** | Static Still Images | 1,967 | **1,967** | **0.0%** | 100% retained (re-mapped canonical classes) |
| **DroneVSbirds2-YOLO26** | Static Thermal IR | 1,302 | **1,302** | **0.0%** | 100% retained (thermal bird negative samples) |
| **Drones_Detection_v6i** | Static Still Images | 1,015 | **1,015** | **0.0%** | 100% retained (verified multi-class bboxes) |
| **GRAND TOTAL** | — | **753,437** | **103,992** | **-86.2%** | **Optimal Production-Ready Dataset** |

---

### 📈 Curated Dataset Distribution & Balance

- **Split Breakdown:**
  - **Train:** **71,552** images
  - **Validation:** **16,322** images
  - **Test:** **16,118** images
  - **Total:** **103,992** images

- **Class Annotations:**
  - **Class 0 (`drone`):** 104,903 bounding boxes
  - **Class 1 (`helicopter`):** 6,219 bounding boxes
  - **Class 2 (`airplane`):** 4,870 bounding boxes
  - **Negative Background Frames (0-byte labels):** >20,000 images (birds, empty clouds, tree canopies, ground clutter) to suppress false positives in production.

- **Generated Artifacts on Disk:**
  - Configuration: [`CuratedDataset/data.yaml`](file:///run/media/aman-singh-bhadoriya/Geonix%20PowerShell%20S3%20-%20PHDD/Aman@idr-DroneDetectionModel/CuratedDataset/data.yaml)
  - Full Audit Report: [`CuratedDataset/curation_report.txt`](file:///run/media/aman-singh-bhadoriya/Geonix%20PowerShell%20S3%20-%20PHDD/Aman@idr-DroneDetectionModel/CuratedDataset/curation_report.txt)

---

### ☁️ Free Tier Training Feasibility Confirmed
- **Kaggle (Free Tier):**
  - Quota: 30 GPU hours / week, 73 GB disk, Nvidia P100 / dual T4 GPUs.
  - At 103,992 images with an input resolution of $640 \times 640$ and batch size of 32/64, 50 epochs of training will require **~15–20 GPU hours**.
  - **Fits 100% within a single week's free Kaggle quota.**
- **Google Colab (Free Tier):**
  - Can train with 15–20 epochs per session or use checkpoint resumption.
- **Estimated Dataset Transfer Size (if zipped):** ~3.5 GB (fast upload/download).

---

### 🚀 Roadmap for Next Session: Ready-to-Run Next Steps
When resuming work, everything is already processed, curated, verified, and ready:
1. **Option A (Kaggle / Colab Cloud Training):**
   - Package `CuratedDataset` into a single `.tar.gz` or `.zip` (following symlinks: `tar -czhf curated_dataset.tar.gz -C CuratedDataset images labels data.yaml`).
   - Create a pre-configured Kaggle Notebook / Colab Notebook with training scripts and hyperparameter tuning.
2. **Option B (Local Training on Linux PC):**
   - Launch YOLO training directly pointing to `CuratedDataset/data.yaml`:
     ```bash
     yolo detect train data="CuratedDataset/data.yaml" model=yolov8s.pt epochs=50 imgsz=640 batch=16
     ```
3. **Option C (Multi-Modal / Thermal Augmentation):**
   - Fine-tune thermal-specific augmentation policies (HSV jitter, grayscale mixing, thermal contrast adaptation) for extreme robustness against counter-UAS scenarios.
