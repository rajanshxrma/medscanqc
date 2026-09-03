"""Ties metadata validation, dataset-prep checks, DICOM conversion, and model
inference into one QC report -- the shared logic behind both `scripts/evaluate.py`
and the FastAPI `/qc/case` endpoint in `api.py`."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from medscanqc.dataset import load_case, load_image_only
from medscanqc.dataprep import validate_case_pair
from medscanqc.dice import dice_score
from medscanqc.dicom_meta import nifti_volume_to_dicom_series, validate_dicom_series
from medscanqc.nifti_meta import validate_label_map, validate_nifti_header
from medscanqc.unet import UNet3D

import nibabel as nib


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> UNet3D:
    model = UNet3D().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _predict(model: UNet3D, img: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    probs = torch.sigmoid(model(x)).cpu().numpy()[0, 0]
    return probs


def run_case_qc(
    image_path: Path,
    label_path: Optional[Path],
    model: Optional[UNet3D],
    device: torch.device,
    case_id: Optional[str] = None,
    include_dicom_check: bool = True,
) -> dict:
    """Build a full QC report for one image (+ optional ground-truth label).

    Returns a JSON-serializable dict with:
      - metadata: NIfTI header validation (+ label validation if provided)
      - dataprep: image/label pair sanity checks (only if label provided)
      - dicom: real pydicom validation of a DICOM series synthesized from
        this volume (see dicom_meta.py for why it's synthesized)
      - segmentation: model prediction summary, plus Dice vs ground truth
        if a label was provided, else a confidence/uncertainty signal
    """
    cid = case_id or Path(image_path).name.replace(".nii.gz", "").replace(".nii", "")
    report: dict = {"case_id": cid}

    img_meta = validate_nifti_header(image_path)
    report["metadata"] = {"image": img_meta.to_dict()}

    if label_path is not None:
        lbl_meta = validate_label_map(label_path, expected_labels={0, 1, 2})
        report["metadata"]["label"] = lbl_meta.to_dict()
        report["dataprep"] = validate_case_pair(image_path, label_path, case_id=cid).to_dict()

    if include_dicom_check:
        img_nii = nib.load(str(image_path))
        volume = np.asarray(img_nii.dataobj).astype(np.float32)
        zooms = tuple(float(z) for z in img_nii.header.get_zooms()[:3])
        with tempfile.TemporaryDirectory() as tmp:
            nifti_volume_to_dicom_series(volume, zooms, tmp, patient_id=f"MEDSCANQC-{cid}")
            report["dicom"] = validate_dicom_series(tmp).to_dict()

    metadata_ok = img_meta.all_passed and report["metadata"].get("label", {}).get("all_passed", True)
    dataprep_ok = report.get("dataprep", {}).get("all_passed", True)
    dicom_ok = report.get("dicom", {}).get("all_passed", True)
    report["qc_passed"] = bool(metadata_ok and dataprep_ok and dicom_ok)

    if model is not None:
        if label_path is not None:
            img, lbl = load_case(image_path, label_path)
        else:
            img, lbl = load_image_only(image_path), None
        probs = _predict(model, img, device)
        pred_mask = (probs >= 0.5).astype(np.float32)
        foreground_voxels = int(pred_mask.sum())
        mean_confidence = float(np.mean(np.abs(probs - 0.5) * 2))  # 0=uncertain, 1=confident

        seg: dict = {
            "predicted_foreground_voxels": foreground_voxels,
            "mean_confidence": round(mean_confidence, 4),
        }
        if lbl is not None:
            seg["dice_vs_ground_truth"] = round(dice_score(pred_mask, lbl), 4)
        else:
            seg["note"] = "no ground truth provided; reporting model confidence only"
        report["segmentation"] = seg
    else:
        report["segmentation"] = {"note": "no model checkpoint loaded; metadata/dataprep checks only"}

    return report
