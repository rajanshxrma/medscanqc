"""Shared paths and constants for the MedScanQC pipeline."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "Task04_Hippocampus"
FIXTURE_DIR = DATA_DIR / "fixture"

RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
REPORT_PATH = RESULTS_DIR / "report.json"

# All Task04_Hippocampus volumes are <= (43, 59, 47) voxels. We pad every
# volume up to a fixed shape so batches can be stacked into dense tensors.
# Chosen to be >= the true max shape and divisible by 8 for the 3-level U-Net.
FIXED_SHAPE = (48, 64, 48)

# Raw dataset.json labels: 0=background, 1=Anterior, 2=Posterior. For the
# segmentation baseline we merge 1+2 into a single "hippocampus" foreground
# class (see README, Limitations) so this is a binary segmentation task.
FOREGROUND_LABELS = (1, 2)

RANDOM_SEED = 1337
