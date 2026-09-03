"""Loads NIfTI (image, label) pairs into fixed-size tensors for the 3D U-Net."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from medscanqc.config import FIXED_SHAPE, FOREGROUND_LABELS


def _pad_or_crop(vol: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Center pad (with zeros) or crop `vol` to exactly `target_shape`."""
    out = np.zeros(target_shape, dtype=vol.dtype)
    src_slices = []
    dst_slices = []
    for src_dim, dst_dim in zip(vol.shape, target_shape):
        if src_dim <= dst_dim:
            pad_before = (dst_dim - src_dim) // 2
            src_slices.append(slice(0, src_dim))
            dst_slices.append(slice(pad_before, pad_before + src_dim))
        else:
            crop_before = (src_dim - dst_dim) // 2
            src_slices.append(slice(crop_before, crop_before + dst_dim))
            dst_slices.append(slice(0, dst_dim))
    out[tuple(dst_slices)] = vol[tuple(src_slices)]
    return out


def load_image_only(image_path: Path) -> np.ndarray:
    """Load, pad, and normalize a single image volume (no label required)."""
    img = np.asarray(nib.load(str(image_path)).dataobj).astype(np.float32)
    img = _pad_or_crop(img, FIXED_SHAPE)

    # z-score normalize on nonzero voxels (typical MRI preprocessing)
    nonzero = img[img > 0]
    if nonzero.size > 0:
        mean, std = float(nonzero.mean()), float(nonzero.std() + 1e-6)
        img = (img - mean) / std
        img[img < -10] = -10  # guard against pad-region artifacts

    return img


def load_case(image_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and pad one case. Returns (image[float32], binary_label[float32])
    both shaped FIXED_SHAPE. Label merges FOREGROUND_LABELS into 1."""
    img = load_image_only(image_path)
    lbl = np.asarray(nib.load(str(label_path)).dataobj).astype(np.int16)
    lbl = _pad_or_crop(lbl, FIXED_SHAPE)
    binary_lbl = np.isin(lbl, FOREGROUND_LABELS).astype(np.float32)
    return img, binary_lbl


def find_cases(image_dir: Path, label_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return sorted (case_id, image_path, label_path) triples present in
    both directories, skipping macOS resource-fork/hidden files."""
    cases = []
    for img_path in sorted(image_dir.glob("hippocampus_*.nii.gz")):
        if img_path.name.startswith("._"):
            continue
        lbl_path = label_dir / img_path.name
        if lbl_path.exists():
            case_id = img_path.name.replace(".nii.gz", "")
            cases.append((case_id, img_path, lbl_path))
    return cases


class HippocampusDataset(Dataset):
    def __init__(self, cases: list[tuple[str, Path, Path]]):
        self.cases = cases

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int):
        case_id, img_path, lbl_path = self.cases[idx]
        img, lbl = load_case(img_path, lbl_path)
        img_t = torch.from_numpy(img).unsqueeze(0)  # (1, D, H, W)
        lbl_t = torch.from_numpy(lbl).unsqueeze(0)
        return img_t, lbl_t, case_id
