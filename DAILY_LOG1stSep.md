# Drone Detection & Tracking — Daily Engineering Log

---

## 📅 Session: September 1, 2026

### 🎯 Key Strategic Decisions
- **Target Classes Defined (3 Classes):**
  - `0`: Drone (UAVs, multirotors, fixed-wing)
  - `1`: Helicopter
  - `2`: Airplane
  - *Non-targets:* Birds, insects, clouds, trees are non-annotated background samples (negative samples).
- **Negative Sample Policy:** Bird images will have empty (0-byte) label files so the model learns to explicitly ignore birds in the sky.

---

### 🛠️ Work Done Today

#### 1. Anti_UAV_1 (Visible RGB Stream) — ✅ Complete & Verified
- Scanned all 200,368 image and label files across train and val splits.
- Detected 3 missing consecutive training labels (`000410`, `000411`, `000412`).
- Fixed and repaired the missing frames using sub-pixel linear coordinate interpolation between ground truth frames `409` and `413`.
- Updated `data.yaml` to align with the unified 3-class standard (`0: drone`, `1: helicopter`, `2: airplane`).
- **Counts:** 142,106 Train + 58,262 Val pairs (0 missing, 0 orphaned).

#### 2. Anti_UAV_1 / IR_dataset (Thermal Infrared Stream) — ✅ Complete & Verified
- Developed automated extraction script `Scripts/extract_ir_frames.py` with resume capability, coordinate boundary clamping, and JPEG quality optimization.
- Extracted and processed all 318 thermal video sequences from `Anti-UAV-RGBT-300`:
  - **Train:** 148,189 images + 148,189 labels
  - **Val:** 60,548 images + 60,548 labels
  - **Test:** 84,178 images + 84,178 labels
  - **Total Extracted:** 292,915 paired thermal samples
- Performed three-layer integrity verification (0 zero-byte files, 0 corrupt JPEGs, 0 gaps).
- Created `IR_dataset/data.yaml` with the canonical 3-class structure.
- Visually plotted and verified 4 random sample bounding boxes on drone thermal heat signatures.

---

### 📊 Dataset Status Summary

* **Anti_UAV_1 (RGB Stream)**
  - Type: Visible Camera
  - Data: 142,106 Train / 58,262 Val
  - Status: READY

* **Anti_UAV_1 (IR Stream)**
  - Type: Thermal Infrared Camera
  - Data: 148,189 Train / 60,548 Val / 84,178 Test
  - Status: READY

* **UAVfly_Labeled**
  - Type: Visible Camera
  - Data: 8,000 Train / 1,661 Val
  - Status: READY

* **Bird_vs_Drone_dataset**
  - Type: Visible Camera
  - Data: ~20,952 Images
  - Status: PENDING FIX (Polygon-to-BBox conversion & Bird label wipe needed)

* **UAVDB_clean**
  - Type: Visible Camera
  - Data: ~5,622 Images
  - Status: PENDING CLEANUP (Filter ~1,963 unmatched images)

* **UAVfly+Bird_vs_drone**
  - Type: Composite Dataset
  - Status: PENDING RE-MERGE (Will rebuild once Bird_vs_Drone is clean)

---

### ⏭️ Next Actions (Tomorrow)
1. Convert polygon segmentation masks to bounding boxes in `Bird_vs_Drone_dataset`.
2. Wipe bird labels (`BTR`, `BV`, `BT`) to 0-byte negative background files.
3. Clean `UAVDB_clean` mismatched image/label pairs.
4. Merge all cleaned datasets into unified master dataset for YOLOv26s.

