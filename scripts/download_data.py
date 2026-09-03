#!/usr/bin/env python3
"""Download and extract the Medical Segmentation Decathlon Task04_Hippocampus
dataset (CC-BY-SA 4.0, ~28MB, no account/license gate).

Source mirror: the same S3 bucket MONAI's DecathlonDataset uses.
Idempotent: skips download/extract if already present.
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
TAR_PATH = RAW_DIR / "Task04_Hippocampus.tar"
EXTRACTED_DIR = RAW_DIR / "Task04_Hippocampus"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        if block_num % 200 == 0 or pct == 100:
            print(f"  downloading... {pct:3d}% ({downloaded // 1024}KB / {total_size // 1024}KB)", flush=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if EXTRACTED_DIR.exists():
        n_images = len(list((EXTRACTED_DIR / "imagesTr").glob("hippocampus_*.nii.gz")))
        print(f"already extracted at {EXTRACTED_DIR} ({n_images} training images found), skipping.")
        return

    if not TAR_PATH.exists():
        print(f"downloading {URL} -> {TAR_PATH}", flush=True)
        urllib.request.urlretrieve(URL, TAR_PATH, reporthook=_progress_hook)
        print("download complete.", flush=True)
    else:
        print(f"tar already present at {TAR_PATH}, skipping download.")

    print(f"extracting {TAR_PATH} -> {RAW_DIR}", flush=True)
    with tarfile.open(TAR_PATH) as tf:
        tf.extractall(RAW_DIR)
    print("extraction complete.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
