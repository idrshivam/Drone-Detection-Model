#!/usr/bin/env python3
"""
=============================================================================
Drone Detection Dataset — Production System Packaging Script
=============================================================================
Materializes the symlinked CuratedDataset into real, standalone files
saved directly onto your local system drive (NVMe SSD) for fast, reliable
training and Kaggle dataset creation without external HDD bottlenecks.

Key Improvements:
  1. Default target is LOCAL SYSTEM STORAGE (/home/aman-singh-bhadoriya/DroneDetectionDataset)
     instead of the external HDD.
  2. Transient I/O Retry Logic: Up to 3 attempts per file with backoff to handle
     transient external HDD / USB read hiccups.
  3. Seamless Resumption: Verifies file size; instantly skips already-copied files,
     and cleanly re-copies any partially-written files.
  4. Disk Head Thrashing Protection: Optimized thread count (default 4 workers)
     for mechanical HDD reads while maximizing NVMe SSD write throughput.
  5. Detailed Progress & Error Logging: Real-time speed/ETA, and failed file logging.

Usage:
    python3 Scripts/package_for_kaggle.py
    python3 Scripts/package_for_kaggle.py --output-dir /custom/path --workers 4
    python3 Scripts/package_for_kaggle.py --dry-run
    python3 Scripts/package_for_kaggle.py --tar
=============================================================================
"""

import os
import sys
import shutil
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


# ─────────────────────────────────────────────────────────────
# Configuration & Defaults
# ─────────────────────────────────────────────────────────────
CURATED_DIR = Path('/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/CuratedDataset')
DEFAULT_OUTPUT = Path.home() / 'DroneDetectionDataset'
KAGGLE_DATASET_SLUG = 'drone-detection-curated'

DATASET_YAML_CONTENT = """\
# Drone Detection Dataset — Curated for YOLO26s Training
# 103,992 images from 13 source datasets
# SSIM-curated keyframes + static photography + thermal IR
# Unified Class: UAV (drone + helicopter + airplane merged)

path: {dataset_path}
train: images/train
val: images/val
test: images/test

nc: 1
names: ['UAV']
"""


KAGGLE_METADATA = {
    "title": "Drone Detection Curated Dataset",
    "id": "YOUR_KAGGLE_USERNAME/" + KAGGLE_DATASET_SLUG,
    "licenses": [{"name": "CC0-1.0"}],
    "keywords": ["drone detection", "YOLO", "object detection", "aerial", "thermal"],
    "resources": []
}


def copy_file_robust(src: Path, dst: Path, max_retries: int = 3) -> tuple:
    """
    Copy a single file, resolving symlinks, with retries for transient HDD/USB errors.
    Returns: (status: str, error_message: str or None)
      status is one of: 'copied', 'skipped', 'failed'
    """
    for attempt in range(1, max_retries + 1):
        try:
            real_src = src.resolve()
            if not real_src.exists():
                return ('failed', f"Source not found: {src} -> {real_src}")

            src_size = real_src.stat().st_size

            # RESUME CHECK: Skip if destination exists and size matches exactly
            if dst.exists():
                try:
                    dst_size = dst.stat().st_size
                    if dst_size == src_size and dst_size > 0:
                        return ('skipped', None)
                    elif src_size == 0 and dst_size == 0:
                        return ('skipped', None)
                except OSError:
                    pass  # File stat error on dst, will overwrite

            # Ensure parent directory exists
            dst.parent.mkdir(parents=True, exist_ok=True)

            # Copy file preserving metadata
            shutil.copy2(str(real_src), str(dst))

            # Verify written file size
            if dst.stat().st_size != src_size:
                raise IOError(f"Size mismatch after copy: expected {src_size}, got {dst.stat().st_size}")

            return ('copied', None)

        except (OSError, IOError, Exception) as err:
            if attempt < max_retries:
                time.sleep(0.3 * attempt)  # Brief backoff before retry
            else:
                return ('failed', f"{src}: {str(err)}")

    return ('failed', f"{src}: max retries exceeded")


def package_split(split_name: str, src_dir: Path, out_dir: Path, file_type: str, workers: int = 4):
    """Package a single split (train/val/test) for images or labels."""
    src_path = src_dir / file_type / split_name
    dst_path = out_dir / file_type / split_name
    dst_path.mkdir(parents=True, exist_ok=True)

    if not src_path.exists():
        print(f"  [WARN] Source split directory does not exist: {src_path}")
        return 0, 0, []

    files = sorted(src_path.glob('*'))
    total = len(files)
    print(f"\n📂 [{file_type.upper()}/{split_name.upper()}] Processing {total:,} files...")

    copied = 0
    skipped = 0
    failed = 0
    failed_logs = []
    start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for f in files:
            dst_file = dst_path / f.name
            futures[executor.submit(copy_file_robust, f, dst_file)] = f

        for i, future in enumerate(as_completed(futures)):
            status, err_msg = future.result()
            if status == 'copied':
                copied += 1
            elif status == 'skipped':
                skipped += 1
            else:
                failed += 1
                if err_msg:
                    failed_logs.append(err_msg)

            # Progress milestone every 5,000 files or at finish
            if (i + 1) % 5000 == 0 or (i + 1) == total:
                elapsed = max(time.time() - start, 0.001)
                rate = (i + 1) / elapsed
                remaining = total - (i + 1)
                eta = remaining / rate if rate > 0 else 0
                pct = ((i + 1) / total) * 100
                print(f"    [{pct:5.1f}%] {i+1:,}/{total:,} | {rate:4.0f} files/s | "
                      f"Copied: {copied:,} | Skipped: {skipped:,} | Failed: {failed} | ETA: {eta:.0f}s")

    elapsed = time.time() - start
    print(f"  ✓ Finished {file_type}/{split_name} in {elapsed:.1f}s — "
          f"{copied:,} copied, {skipped:,} skipped (already present), {failed} failed.")
    return copied, failed, failed_logs


def main():
    parser = argparse.ArgumentParser(
        description='Package CuratedDataset symlinks into real files on local system storage'
    )
    parser.add_argument(
        '--output-dir', type=str, default=str(DEFAULT_OUTPUT),
        help=f'Output directory on local system (default: {DEFAULT_OUTPUT})'
    )
    parser.add_argument(
        '--workers', type=int, default=4,
        help='Concurrent copy workers (default: 4 to prevent HDD thrashing)'
    )
    parser.add_argument(
        '--tar', action='store_true',
        help='Also generate a compressed .tar.gz archive in the output parent directory'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Check source files and available disk space without copying'
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    print("=" * 70)
    print(" 🚁 DRONE DETECTION — LOCAL SYSTEM DATASET PACKAGER")
    print("=" * 70)
    print(f"Source (Symlinked Curation): {CURATED_DIR}")
    print(f"Destination (Local System)  : {out_dir}")
    print(f"Parallel Worker Threads    : {args.workers}")

    # 1. Verify Source
    if not CURATED_DIR.exists():
        print(f"\n❌ ERROR: Source CuratedDataset not found at: {CURATED_DIR}")
        sys.exit(1)

    # 2. File audit
    print("\nAuditing files in source splits:")
    total_files = 0
    split_counts = {}
    for file_type in ['images', 'labels']:
        for split in ['train', 'val', 'test']:
            split_dir = CURATED_DIR / file_type / split
            count = len(list(split_dir.glob('*'))) if split_dir.exists() else 0
            split_counts[f"{file_type}/{split}"] = count
            total_files += count
            print(f"  - {file_type}/{split:<5}: {count:7,d} files")
    print(f"Total files to package: {total_files:,}")

    # 3. Check System Disk Space
    check_target = out_dir if out_dir.exists() else out_dir.parent
    check_target.mkdir(parents=True, exist_ok=True)
    disk_usage = shutil.disk_usage(check_target)
    free_gb = disk_usage.free / (1024**3)
    total_gb = disk_usage.total / (1024**3)
    print(f"\nLocal System Storage ({check_target}):")
    print(f"  Free Space : {free_gb:.1f} GB / {total_gb:.1f} GB")
    
    # Needs ~15 GB for 104k images + labels uncompressed
    estimated_need_gb = 15.0
    if free_gb < estimated_need_gb:
        print(f"⚠️  WARNING: Less than {estimated_need_gb:.1f} GB available. You may run out of space!")
        if not args.dry_run:
            ans = input("Continue anyway? (y/n): ").strip().lower()
            if ans != 'y':
                sys.exit(0)
    else:
        print(f"  ✓ Ample storage available ({free_gb:.1f} GB free, estimated ~12-15 GB needed).")

    if args.dry_run:
        print("\n[DRY RUN] Verification complete. No files were copied.")
        return

    # 4. Create Destination Root
    out_dir.mkdir(parents=True, exist_ok=True)

    # 5. Execute Copy Process
    print("\n" + "=" * 70)
    print(f"Starting transfer to local system storage: {out_dir}")
    print("=" * 70)

    total_copied = 0
    total_failed = 0
    all_failed_logs = []
    start_total = time.time()

    for file_type in ['images', 'labels']:
        for split in ['train', 'val', 'test']:
            copied, failed, logs = package_split(
                split, CURATED_DIR, out_dir, file_type, workers=args.workers
            )
            total_copied += copied
            total_failed += failed
            all_failed_logs.extend(logs)

    total_elapsed = time.time() - start_total
    print("\n" + "=" * 70)
    print(f"🏁 TRANSFER SUMMARY")
    print(f"  Successfully copied : {total_copied:,}")
    print(f"  Failed              : {total_failed:,}")
    print(f"  Total elapsed time  : {total_elapsed / 60:.2f} minutes")
    print("=" * 70)

    # Log errors if any
    if all_failed_logs:
        error_log_path = out_dir / 'errors.log'
        with open(error_log_path, 'w') as f:
            for line in all_failed_logs:
                f.write(line + '\n')
        print(f"⚠️  Errors recorded in: {error_log_path}")

    # 6. Generate configuration files
    # Local YOLO data.yaml
    local_yaml_path = out_dir / 'data.yaml'
    local_yaml_path.write_text(DATASET_YAML_CONTENT.format(dataset_path=str(out_dir)))
    print(f"✓ Created local training config: {local_yaml_path}")

    # Kaggle dataset.yaml
    kaggle_yaml_path = out_dir / 'dataset.yaml'
    kaggle_yaml_path.write_text(DATASET_YAML_CONTENT.format(dataset_path=f"/kaggle/input/{KAGGLE_DATASET_SLUG}"))
    print(f"✓ Created Kaggle training config: {kaggle_yaml_path}")

    # Kaggle dataset-metadata.json
    meta_path = out_dir / 'dataset-metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(KAGGLE_METADATA, f, indent=2)
    print(f"✓ Created Kaggle metadata: {meta_path}")

    # Calculate actual output size on system disk
    print("\nCalculating packaged dataset size on system drive...")
    total_bytes = sum(f.stat().st_size for f in out_dir.rglob('*') if f.is_file())
    print(f"Total Packaged Size: {total_bytes / (1024**3):.2f} GB")

    # Optional tarball
    if args.tar:
        print("\nCreating compressed .tar.gz archive for upload...")
        tar_path = out_dir.parent / f'{KAGGLE_DATASET_SLUG}.tar.gz'
        start_tar = time.time()
        os.system(f'tar -czf "{tar_path}" -C "{out_dir}" .')
        tar_size = tar_path.stat().st_size / (1024**3)
        print(f"✓ Archive created: {tar_path} ({tar_size:.2f} GB) in {(time.time() - start_tar)/60:.1f}m")

    print(f"""
======================================================================
🎉 SUCCESS! Dataset is now saved locally on your system:
   {out_dir}

Next steps:
1. To train locally using YOLO26:
   yolo detect train data="{local_yaml_path}" model=yolo26s.pt epochs=50 imgsz=640

2. To upload to Kaggle:
   cd "{out_dir}"
   kaggle datasets create -p .
======================================================================
""")


if __name__ == '__main__':
    main()
