"""FastAPI QC-report service.

Endpoints:
  GET  /health                 -- liveness + whether a model checkpoint is loaded
  GET  /qc/case/{case_id}      -- QC report for a case in the configured data dir
                                   (metadata + dataprep + DICOM checks + Dice vs
                                   ground truth, since fixture/raw cases ship labels)
  POST /qc/upload               -- QC report for an uploaded NIfTI volume
                                   (metadata + DICOM checks + model confidence;
                                   no Dice, since no ground truth is uploaded)

Model checkpoint and data directory are resolved at import time from env vars
so tests can point both at small fixtures:
  MEDSCANQC_CHECKPOINT  (default: checkpoints/unet3d.pt)
  MEDSCANQC_DATA_DIR    (default: data/raw/Task04_Hippocampus)
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from medscanqc.config import CHECKPOINT_DIR, RAW_DATA_DIR
from medscanqc.dataset import find_cases
from medscanqc.qc_pipeline import load_model, pick_device, run_case_qc

app = FastAPI(title="MedScanQC", version="0.1.0")

_CHECKPOINT_PATH = Path(os.environ.get("MEDSCANQC_CHECKPOINT", str(CHECKPOINT_DIR / "unet3d.pt")))
_DATA_DIR = Path(os.environ.get("MEDSCANQC_DATA_DIR", str(RAW_DATA_DIR)))

_device = pick_device()
_model = None
if _CHECKPOINT_PATH.exists():
    _model = load_model(_CHECKPOINT_PATH, _device)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "device": str(_device),
        "data_dir": str(_DATA_DIR),
    }


@app.get("/qc/case/{case_id}")
def qc_case(case_id: str) -> JSONResponse:
    cases = find_cases(_DATA_DIR / "imagesTr", _DATA_DIR / "labelsTr")
    match = next((c for c in cases if c[0] == case_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"case '{case_id}' not found in {_DATA_DIR}")

    _, image_path, label_path = match
    report = run_case_qc(image_path, label_path, _model, _device, case_id=case_id)
    return JSONResponse(content=report)


@app.post("/qc/upload")
async def qc_upload(file: UploadFile) -> JSONResponse:
    if not file.filename or not (file.filename.endswith(".nii") or file.filename.endswith(".nii.gz")):
        raise HTTPException(status_code=400, detail="expected a .nii or .nii.gz file")

    with tempfile.TemporaryDirectory() as tmp:
        suffix = ".nii.gz" if file.filename.endswith(".nii.gz") else ".nii"
        tmp_path = Path(tmp) / f"upload{suffix}"
        with open(tmp_path, "wb") as out:
            shutil.copyfileobj(file.file, out)

        try:
            report = run_case_qc(
                tmp_path,
                label_path=None,
                model=_model,
                device=_device,
                case_id=Path(file.filename).name,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"could not process upload: {exc}") from exc

    return JSONResponse(content=report)
