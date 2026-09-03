#!/usr/bin/env python3
"""Copy a small, deterministic subset of the full dataset into data/fixture/
so the repo (and CI) can run end-to-end without depending on the full
Task04_Hippocampus download staying available.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "Task04_Hippocampus"
FIXTURE_DIR = REPO_ROOT / "data" / "fixture"

N_FIXTURE_CASES = 8


def main() -> None:
    images_src = RAW_DIR / "imagesTr"
    labels_src = RAW_DIR / "labelsTr"
    if not images_src.exists():
        print(f"error: {images_src} not found. Run scripts/download_data.py first.", file=sys.stderr)
        sys.exit(1)

    images_dst = FIXTURE_DIR / "imagesTr"
    labels_dst = FIXTURE_DIR / "labelsTr"
    images_dst.mkdir(parents=True, exist_ok=True)
    labels_dst.mkdir(parents=True, exist_ok=True)

    case_files = sorted(
        f for f in images_src.glob("hippocampus_*.nii.gz") if not f.name.startswith("._")
    )[:N_FIXTURE_CASES]

    copied = 0
    for img_path in case_files:
        lbl_path = labels_src / img_path.name
        if not lbl_path.exists():
            continue
        shutil.copy2(img_path, images_dst / img_path.name)
        shutil.copy2(lbl_path, labels_dst / img_path.name)
        copied += 1
        print(f"  copied {img_path.name}")

    print(f"wrote {copied} fixture cases to {FIXTURE_DIR}")


if __name__ == "__main__":
    main()
