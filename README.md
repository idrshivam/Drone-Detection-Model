# Drone Detection & Tracking — YOLO26s (IDR Handover)

Real-time **Counter-UAV / Air-to-Air Drone Detection** pipeline built on **YOLO26s** (`yolo26s.pt`, COCO-pretrained) combining visible RGB, thermal infrared (LWIR), bird-negative samples, and 4K air-to-air (`Uav2Uav`) footage.

- **Author:** Aman Singh Bhadoriya (IDR Project Exit Handover — December 22, 2026)
- **Active Work Period:** August 25, 2026 – October 27, 2026
- **HDD Handover Folder:** `Aman@idr-DroneDetectionModel/`
- **Primary Handover Document:** [`Drone Detection Project Documentation.pdf`](./Drone%20Detection%20Project%20Documentation.pdf) (also `.docx`)

---

## Key Results Summary

### Training Progression (Kaggle Tesla T4, `imgsz=640`, `batch=23`, 38 Epochs)

Both training runs used the **103,992-pair** curated dataset (pre-`Uav2Uav` blend).

| Run | Folder | Precision | Recall | mAP@50 | mAP@50-95 | Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Run 1 (3-Class Baseline)** | `Training_Results/V1Result_3Class/` | 86.13% | 86.33% | 89.68% | 49.62% | 11.39 h |
| **Run 2 (Unified Class-0 `UAV`)** | `Training_Results/Reannotation_V1_UAV/` | **95.69%** | **93.94%** | **95.94%** | **55.62%** | 11.50 h |

> **Important Checkpoint Note:** Although Run 2 labels were collapsed to class `0` (`UAV`), the Oct 10 Kaggle run's `dataset.yaml` still listed `nc: 3` (`drone`, `helicopter`, `airplane`). Therefore `best.pt` internally has `nc=3` (only class `0` received training boxes). When continuing on the updated `nc=1` notebook, use `TRANSFER_LEARNING` mode inside `kaggle_drone_yolo26s_training.py` instead of strict `RESUME`.

### Out-of-Domain Peer Benchmark (66 Real-World Images + `droneVideo.mp4`)

| Model | Params / Size | 66-Image Recall | Boxes | Mean Conf | `droneVideo.mp4` (286 frames) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26s (Ours)** | 9.95M / 38.5 MB | **41 / 66 (62.1%)** | **51** | **0.721** | 226 / 286 (79.0%), conf 0.595 |
| Aradhana IDR | 3.01M / 6.0 MB | 36 / 66 (54.5%) | 39 | 0.521 | 263 / 286 (92.0%), conf 0.604* |
| Utkarsh IDR | 3.01M / 6.0 MB | 7 / 66 (10.6%) | 8 | 0.359 | 170 / 286 (59.4%), conf 0.448 |

*\*Aradhana's higher raw frame count includes false positives on the operator's handheld remote controller at T=2.0s; YOLO26s tracks cleanly onto the drone airframe.*

---

## Dataset Pipeline Overview

| Stage | Count | Details |
| :--- | ---: | :--- |
| Raw cleaned & standardized (13 datasets) | 753,437 | RGB + Thermal IR + MATLAB `.mat` extraction + bird 0-byte negatives |
| After SSIM keyframe curation (`SSIM >= 0.92`) | 103,992 | `-86.2%` redundant video frames removed (used for Runs 1 & 2) |
| After 4K `Uav2Uav` blend (Oct 24, 2026) | **113,993** | **78,552 train / 17,821 val / 17,620 test** (staged for next training run) |

**Kaggle Datasets:**
- Run 1 (3-class, 103,992 pairs): `amansinghbhadoriyads/drone-detection-curated-dataset`
- Run 2 (class-0 `UAV` labels, 103,992 pairs): `amansinghbhadoriyads/updatedannotation-dataset`

---

## Repository Layout (Tracked vs. Stored Externally)

```text
Aman@idr-DroneDetectionModel/
├── README.md                                  # Project overview & handover guide
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Excludes datasets, weights, videos & bulky binaries
├── Drone Detection Project Documentation.pdf  # Complete 14-page exit handover doc (also .docx)
├── YOLO26s_UAV_Model_Report_V1.md             # Technical model evaluation report (Markdown)
├── project_context.md                         # Initial project plan & upstream dataset links
├── DAILY_LOG1stSep.md                         # Session 1 log (Anti-UAV RGB & IR extraction)
├── DAILY_LOG_Session2.md                      # Session 2 log (cleaning, Halmstad .mat, audit)
├── DAILY_LOG_Session3.md                      # Session 3 log (SSIM keyframe curation)
├── kaggle_drone_yolo26s_training.ipynb        # Production Kaggle notebook (auto-mode + live logs)
├── kaggle_drone_yolo26s_training.py           # Script equivalent of Kaggle notebook
├── Scripts/                                   # Data cleaning, extraction, curation, blending & report scripts
│   └── verification_and_tests/                # Visual verification & dry-run test helpers
├── Evaluation_and_Testing/                    # Test scripts, configs & evaluation JSON summaries
│   └── test_eval_results/*.json               # Per-image (66) & video telemetry metrics
├── Training_Results/                          # CSV metrics, args.yaml, training_info.json & configs
│   └── Kaggle_Configs/                        # Dataset YAML & Kaggle metadata files
└── Reports/report_figures/                    # Lightweight summary charts (PNG)
```

### Tracked Essential Weights & Reports
This private repository tracks the essential handover binaries directly (~171 MB total):
- `Training_Results/Reannotation_V1_UAV/drone_training/yolo26s_drone/weights/best.pt` (38.5 MB — **Final Run 2 best**)
- `Training_Results/Reannotation_V1_UAV/drone_training/yolo26s_drone/weights/last.pt` (38.5 MB — Run 2 resume checkpoint)
- `Training_Results/V1Result_3Class/results/drone_training/yolo26s_drone/weights/best.pt` (38.5 MB — Run 1 3-class baseline best)
- `YOLO26s_UAV_Defense_Evaluation_Report.pdf` (56.1 MB — 15-page defense benchmark report)

### Stored Externally (Excluded from Git via `.gitignore`)
To keep the repository manageable, the following stay on the **HDD (`Aman@idr-DroneDetectionModel/`)** or Kaggle:
- **Datasets & raw archives:** `CuratedDataset/` (113,993 pairs), `newDatasets/`, `OneDrive_1_10-16-2026*.zip` (13.4 GB)
- **Intermediate checkpoints:** `epoch0.pt`–`epoch35.pt`, Run 1 `last.pt`, and duplicate base `yolo26*.pt` files
- **Test media & duplicate outputs:** `Evaluation_and_Testing/Test_Images/`, `runs/`, `detected_samples/`, duplicate `Reports/YOLO26s_UAV_Defense_Evaluation_Report.pdf`, 300-DPI contact sheets
- **Raw verbose console logs:** `Logs/Kaggle_Training_Logs/`

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Materialize symlinked CuratedDataset to a fast local SSD (recommended)
python3 Scripts/package_for_kaggle.py --output-dir /path/to/ssd/DroneDetectionDataset

# 3. Run interactive detector test UI (webcam / IP cam / image / video)
python3 Evaluation_and_Testing/test_detector.py

# 4. Run full 66-image + droneVideo.mp4 peer benchmark (UAV labels)
python3 Evaluation_and_Testing/run_full_test_evaluation.py

# 5. Regenerate exit documentation (.docx & .pdf) or 15-page defense PDF
python3 Scripts/generate_exit_documentation.py
python3 Scripts/generate_final_report_pdf.py
```

---

## Recommended Next Steps
1. **Train / fine-tune on all 113,993 pairs** (including the 10,001 new 4K `Uav2Uav` frames) using `TRANSFER_LEARNING` mode (`nc=3 → nc=1`). Cap total epochs at **50–60**.
2. **Run full held-out test evaluation** across all 17,620 test images on GPU (`model.val(split='test')`) and benchmark thermal IR sequences separately.
3. **Edge deployment:** Export `best.pt` to **TensorRT FP16/INT8** for Jetson Orin, add **ByteTrack** temporal tracking, and apply **SAHI** tiling for 4K fixed surveillance cameras.
4. **Future scope:** Integrate the unprocessed **Event camera** stream (`Utkarsh IDR/FRED/`) for RGB + IR + Event multi-modal fusion.
