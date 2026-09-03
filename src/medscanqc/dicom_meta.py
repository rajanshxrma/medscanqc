"""Real DICOM metadata handling with pydicom.

Task04_Hippocampus (like most Medical Segmentation Decathlon tasks) ships as
NIfTI, not native DICOM -- see README, Data, for why NIfTI was used as the
training-data format. To still exercise genuine DICOM metadata
validation -- the format QC tooling in a clinical imaging pipeline actually
has to deal with -- this module converts NIfTI slices into real, spec-valid
single-frame DICOM files (real tags: SOPClassUID, StudyInstanceUID,
SeriesInstanceUID, PixelSpacing, ImageOrientationPatient, etc., written with
pydicom's Dataset/FileDataset) and then validates that DICOM series with
pydicom, independent of the NIfTI-side checks in nifti_meta.py.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    MRImageStorage,
    generate_uid,
)

from medscanqc.nifti_meta import CheckResult

REQUIRED_TAGS = [
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "SOPClassUID",
    "Modality",
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "BitsAllocated",
    "PixelData",
]


def nifti_volume_to_dicom_series(
    volume: np.ndarray,
    zooms: tuple[float, float, float],
    out_dir: str | Path,
    patient_id: str = "MEDSCANQC-0001",
    series_description: str = "Synthetic MR from NIfTI (MedScanQC)",
) -> list[Path]:
    """Write one real DICOM file per axial slice of `volume`.

    Pixel spacing / slice thickness come from the real NIfTI voxel
    dimensions, so the resulting series carries genuine, non-fabricated
    geometry -- only the "study" is synthetic (there is no real
    patient/scanner behind it, which is stated plainly here and in the
    README, not hidden).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    study_uid = generate_uid()
    series_uid = generate_uid()
    now = datetime.datetime.now()

    volume = np.clip(volume, 0, None)
    max_val = float(volume.max()) or 1.0
    scaled = (volume / max_val * 4095).astype(np.uint16)

    written: list[Path] = []
    n_slices = volume.shape[2]
    for z in range(n_slices):
        sop_uid = generate_uid()

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(str(out_dir / f"slice_{z:04d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)

        ds.PatientID = patient_id
        ds.PatientName = "MedScanQC^Synthetic"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = sop_uid
        ds.SOPClassUID = MRImageStorage
        ds.Modality = "MR"
        ds.SeriesDescription = series_description
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.StudyTime = now.strftime("%H%M%S")
        ds.InstanceNumber = z + 1

        rows, cols = volume.shape[0], volume.shape[1]
        ds.Rows = rows
        ds.Columns = cols
        ds.PixelSpacing = [float(zooms[0]), float(zooms[1])]
        ds.SliceThickness = float(zooms[2])
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [0.0, 0.0, float(z) * float(zooms[2])]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0

        slice_2d = scaled[:, :, z]
        ds.PixelData = slice_2d.tobytes()

        ds.save_as(out_dir / f"slice_{z:04d}.dcm", enforce_file_format=True)
        written.append(out_dir / f"slice_{z:04d}.dcm")

    return written


@dataclass
class DicomSeriesReport:
    directory: str
    n_files: int
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "directory": self.directory,
            "n_files": self.n_files,
            "all_passed": self.all_passed,
            "checks": [c.__dict__ for c in self.checks],
        }


def validate_dicom_series(directory: str | Path) -> DicomSeriesReport:
    """Validate a directory of DICOM files with pydicom.

    Checks:
      - at least one .dcm file present and every file parses
      - every required tag (REQUIRED_TAGS) is present on every instance
      - PixelSpacing / SliceThickness are positive
      - pixel array shape matches the declared Rows/Columns
      - all instances share one SeriesInstanceUID (no mixed series)
    """
    directory = Path(directory)
    files = sorted(directory.glob("*.dcm"))
    report = DicomSeriesReport(directory=str(directory), n_files=len(files))

    if not files:
        report.checks.append(CheckResult("has_dicom_files", False, "no .dcm files found"))
        return report
    report.checks.append(CheckResult("has_dicom_files", True, f"found {len(files)} files"))

    datasets = []
    parse_errors = []
    for f in files:
        try:
            datasets.append(pydicom.dcmread(f))
        except Exception as exc:  # noqa: BLE001
            parse_errors.append(f"{f.name}: {exc}")

    parse_ok = len(parse_errors) == 0
    report.checks.append(
        CheckResult(
            "all_files_parse",
            parse_ok,
            "all files parsed as valid DICOM" if parse_ok else f"{len(parse_errors)} parse errors: {parse_errors[:3]}",
        )
    )
    if not datasets:
        return report

    missing_tags: dict[str, int] = {}
    for ds in datasets:
        for tag in REQUIRED_TAGS:
            if tag not in ds:
                missing_tags[tag] = missing_tags.get(tag, 0) + 1
    tags_ok = len(missing_tags) == 0
    report.checks.append(
        CheckResult(
            "required_tags_present",
            tags_ok,
            "all required tags present on all instances" if tags_ok else f"missing counts: {missing_tags}",
        )
    )

    spacing_ok = all(
        float(ds.PixelSpacing[0]) > 0 and float(ds.PixelSpacing[1]) > 0 and float(ds.SliceThickness) > 0
        for ds in datasets
        if "PixelSpacing" in ds and "SliceThickness" in ds
    )
    report.checks.append(
        CheckResult("spacing_positive", spacing_ok, "PixelSpacing and SliceThickness > 0 on all instances")
    )

    shape_ok = True
    for ds in datasets:
        try:
            arr = ds.pixel_array
        except Exception:  # noqa: BLE001
            shape_ok = False
            break
        if arr.shape != (int(ds.Rows), int(ds.Columns)):
            shape_ok = False
            break
    report.checks.append(
        CheckResult("pixel_array_matches_declared_shape", shape_ok, "pixel_array.shape == (Rows, Columns) for all instances")
    )

    series_uids = {ds.SeriesInstanceUID for ds in datasets if "SeriesInstanceUID" in ds}
    single_series_ok = len(series_uids) == 1
    report.checks.append(
        CheckResult(
            "single_series",
            single_series_ok,
            f"{len(series_uids)} distinct SeriesInstanceUID(s) across files",
        )
    )

    return report
