# Drone Detection & Tracking — Project Context

> Read this before doing anything else. This file exists so work can resume from any IDE/session without re-explaining.

---

## 1. Project Goal

Build a production-grade, real-time drone detection & tracking model for surveillance. Long-term target: multi-modal fusion (RGB + IR + Event camera) robust to night, low light, occlusion, bad weather, and fast-moving targets.

---

## 2. Current Model Decision

**Model: YOLO26s**

- Chosen over nano (YOLO26n) because of the accuracy/discrimination need: S gives ~+6.3 mAP over N (≈47.2 vs ≈40.9 mAP on COCO val) at roughly 2.2x latency (≈87.2ms vs ≈38.9ms CPU). Training-time accuracy matters more right now than edge inference speed, so S is the right trade. Can distill to N later once edge deployment becomes the priority.
- Chosen over YOLOv8/YOLO11 because of **ProgLoss + STAL** (small-target-aware label assignment) — targets small/close-range drone detection directly — and its NMS-free, end-to-end architecture, which helps with bird/drone box-selection confusion.
- **Starting point: official Ultralytics COCO-pretrained checkpoint `yolo26s.pt`** — not a random/blank model, and not resumed from any prior weights (different architectures aren't weight-compatible with each other). This is standard transfer learning: the checkpoint already knows general vision (edges/shapes/textures); training teaches it "drone" specifically.

---

## 3. Dataset Strategy

**One combined, shuffled dataset — trained in a single run. No sequential/chunked training** (e.g. micro → macro → birds → IR → night). Chunked training risks catastrophic forgetting: the model drifts toward whatever it saw most recently and can lose earlier-learned patterns. Every training batch should be a random mix of all conditions.

**Base dataset:** `Combined_Drone_Dataset` (existing, keep as the foundation — don't discard).

**Extend with a targeted supplementary set covering:**
- Full angle coverage — ground-level, elevated, overhead, every viewpoint.
- Full scale range — smallest/farthest shots to biggest/closest shots.
- **Drone + bird in the same composition image**, with only the drone bounding-boxed (bird = implicit background). Same principle as before, applied at the composite-scene level for stronger in-frame discrimination.

**New sources to pull in for bird+drone co-occurrence:**

| Source | Link | Access | Notes |
|---|---|---|---|
| Halmstad Multi-Sensor Drone Dataset | https://github.com/DroneDetectionThesis/Drone-detection-dataset | Instant | RGB+IR, labels: drone/bird/airplane/helicopter. Annotations in `.mat` — needs conversion to YOLO txt. Also helps IR coverage. |
| Roboflow: bird-and-drone (AntiUAV9) | https://universe.roboflow.com/antiuav-9-aniket/bird-and-drone | Instant | 1,302 images, exports directly to YOLO format |
| Roboflow: drone-vs-bird (dam) | https://universe.roboflow.com/dam-tpuul/drone-vs-bird-lanzg | Instant | 2,920 images, YOLO format |
| Kaggle: Bird vs Drone | https://www.kaggle.com/datasets/stealthknight/bird-vs-drone | Instant | 20,925 images, already YOLO-formatted |
| Distant Bird Detection Dataset | https://github.com/kakitamedia/drone_dataset | Instant | 47,260 bird-only images, drone-camera perspective, MIT license, JSON annotations — extra empty-label negatives |
| Drone-vs-Bird Detection Challenge (WOSDETC) | https://github.com/wosdetc/challenge | Request-based (email wosdetc@googlegroups.com, sign data-use agreement) | Academic gold-standard benchmark for this exact problem — worth requesting despite the wait |

**Post-download processing required for all of the above:** most sources label both "bird" and "drone" classes. Strip the "bird" class entirely (keep only drone boxes) so a bird-in-frame becomes implicit background. Roboflow exports support class remap/omit directly; Halmstad (`.mat`) and the JSON-based sets need a custom conversion script (not yet written).

---

## 4. Immediate Next Steps

1. [ ] Write conversion script: strip a specified class from YOLO-format labels (reusable across all sources).
2. [ ] Write `.mat` → YOLO txt converter for Halmstad dataset.
3. [ ] Write JSON → YOLO txt converter for Distant Bird Detection Dataset.
4. [ ] Download all instant-access sources; send WOSDETC request.
5. [ ] Shoot/collect custom multi-angle, multi-scale drone footage to fill remaining gaps (ground-level, elevated, overhead; tiny-far to huge-close).
6. [ ] Merge everything into an expanded `Combined_Drone_Dataset_v2`.
7. [ ] Download official `yolo26s.pt` COCO-pretrained checkpoint from Ultralytics.
8. [ ] Train YOLO26s on the full merged, shuffled dataset in a single run (no chunking).
9. [ ] Set up quantitative eval tracking (mAP, precision/recall, FPS) from this point forward.
10. [ ] IR pipeline (frames already extracted, not yet trained/evaluated).
11. [ ] Event-camera pipeline — not started.

---

## 5. Known Infra Constraints To Plan Around

- HDD-based storage has caused GPU idle time waiting on I/O in past runs — more SSD storage recommended.
- Cloud session time limits (e.g. Kaggle ~12hr) can interrupt long runs — factor this into training schedule if using cloud compute again.
