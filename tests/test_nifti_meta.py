from pathlib import Path

import nibabel as nib
import numpy as np

from medscanqc.nifti_meta import validate_label_map, validate_nifti_header


def test_valid_fixture_image_passes(one_fixture_case):
    _, img_path, _ = one_fixture_case
    report = validate_nifti_header(img_path)
    assert report.all_passed, report.to_dict()


def test_valid_fixture_label_passes(one_fixture_case):
    _, _, lbl_path = one_fixture_case
    report = validate_label_map(lbl_path, expected_labels={0, 1, 2})
    assert report.all_passed, report.to_dict()


def test_nonexistent_file_fails_gracefully():
    report = validate_nifti_header("/no/such/file.nii.gz")
    assert not report.all_passed
    assert report.checks[0].name == "file_loads"
    assert not report.checks[0].passed


def test_corrupt_file_fails(tmp_path: Path):
    bad = tmp_path / "corrupt.nii.gz"
    bad.write_bytes(b"not a real nifti file")
    report = validate_nifti_header(bad)
    assert not report.all_passed


def test_4d_volume_fails_is_3d_check(tmp_path: Path):
    data = np.zeros((4, 4, 4, 2), dtype=np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    path = tmp_path / "4d.nii.gz"
    nib.save(img, path)
    report = validate_nifti_header(path)
    is_3d_check = next(c for c in report.checks if c.name == "is_3d_volume")
    assert not is_3d_check.passed


def test_nan_voxels_detected(tmp_path: Path):
    data = np.zeros((4, 4, 4), dtype=np.float32)
    data[0, 0, 0] = np.nan
    img = nib.Nifti1Image(data, affine=np.eye(4))
    path = tmp_path / "nan.nii.gz"
    nib.save(img, path)
    report = validate_nifti_header(path)
    nan_check = next(c for c in report.checks if c.name == "no_nan_inf_voxels")
    assert not nan_check.passed


def test_out_of_range_label_values_detected(tmp_path: Path):
    data = np.zeros((4, 4, 4), dtype=np.float32)
    data[0, 0, 0] = 7  # not in {0,1,2}
    img = nib.Nifti1Image(data, affine=np.eye(4))
    path = tmp_path / "bad_label.nii.gz"
    nib.save(img, path)
    report = validate_label_map(path, expected_labels={0, 1, 2})
    range_check = next(c for c in report.checks if c.name == "label_values_in_expected_set")
    assert not range_check.passed


def test_empty_label_flagged(tmp_path: Path):
    data = np.zeros((4, 4, 4), dtype=np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    path = tmp_path / "empty_label.nii.gz"
    nib.save(img, path)
    report = validate_label_map(path, expected_labels={0, 1, 2})
    fg_check = next(c for c in report.checks if c.name == "label_has_foreground")
    assert not fg_check.passed
    assert not report.all_passed
