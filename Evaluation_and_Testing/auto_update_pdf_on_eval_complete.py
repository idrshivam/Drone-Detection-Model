#!/usr/bin/env python3
import time
import os
import subprocess
from pathlib import Path

bench_dir = Path('/home/aman-singh-bhadoriya/DroneDetectionDataset/runs/val/test_eval_benchmark')
pdf_script = Path('/home/aman-singh-bhadoriya/DroneDetectionDataset/generate_final_report_pdf.py')

print("Starting monitor: Waiting for test set evaluation completion...")
while True:
    pr_curve = bench_dir / 'PR_curve.png'
    conf_mat = bench_dir / 'confusion_matrix.png'
    if pr_curve.exists() and conf_mat.exists():
        print("Test evaluation finished! Regenerating PDF with test PR curves...")
        time.sleep(2)
        subprocess.run(['python3', str(pdf_script)], check=True)
        print("Final PDF regenerated successfully!")
        break
    time.sleep(15)
