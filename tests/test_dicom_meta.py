from pathlib import Path

import numpy as np
import pydicom

from medscanqc.dicom_meta import nifti_volume_to_dicom_series, validate_dicom_series


def test_converted_series_is_valid_dicom(tmp_path: Path):
    volume = np.random.rand(20, 24, 8).astype(np.float32) * 500
    files = nifti_volume_to_dicom_series(volume, (1.0, 1.0, 1.5), tmp_path)
    assert len(files) == 8
    for f in files:
        ds = pydicom.dcmread(f)
        assert ds.Modality == "MR"
        assert ds.Rows == 20 and ds.Columns == 24

    report = validate_dicom_series(tmp_path)
    assert report.all_passed, report.to_dict()
    assert report.n_files == 8


def test_missing_directory_fails():
    report = validate_dicom_series("/no/such/dicom/dir")
    assert not report.all_passed
    assert not report.checks[0].passed


def test_corrupt_dicom_file_detected(tmp_path: Path):
    (tmp_path / "not_dicom.dcm").write_bytes(b"garbage bytes, not a dicom file")
    report = validate_dicom_series(tmp_path)
    parse_check = next(c for c in report.checks if c.name == "all_files_parse")
    assert not parse_check.passed


def test_mixed_series_detected(tmp_path: Path):
    volume = np.random.rand(10, 10, 3).astype(np.float32) * 100
    nifti_volume_to_dicom_series(volume, (1.0, 1.0, 1.0), tmp_path / "a", patient_id="A")
    nifti_volume_to_dicom_series(volume, (1.0, 1.0, 1.0), tmp_path / "b", patient_id="B")

    merged = tmp_path / "merged"
    merged.mkdir()
    for f in list((tmp_path / "a").glob("*.dcm")) + list((tmp_path / "b").glob("*.dcm")):
        (merged / f.name if not (merged / f.name).exists() else merged / f"dup_{f.name}").write_bytes(f.read_bytes())

    report = validate_dicom_series(merged)
    series_check = next(c for c in report.checks if c.name == "single_series")
    assert not series_check.passed
