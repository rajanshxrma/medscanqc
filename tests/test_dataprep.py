from pathlib import Path

import nibabel as nib
import numpy as np

from medscanqc.dataprep import validate_case_pair


def test_valid_fixture_pair_passes(one_fixture_case):
    _, img_path, lbl_path = one_fixture_case
    report = validate_case_pair(img_path, lbl_path)
    assert report.all_passed, report.to_dict()


def test_shape_mismatch_detected(tmp_path: Path):
    img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine=np.eye(4))
    lbl = nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.float32), affine=np.eye(4))
    img_path, lbl_path = tmp_path / "img.nii.gz", tmp_path / "lbl.nii.gz"
    nib.save(img, img_path)
    nib.save(lbl, lbl_path)

    report = validate_case_pair(img_path, lbl_path)
    shape_check = next(c for c in report.checks if c.name == "shape_match")
    assert not shape_check.passed
    assert not report.all_passed


def test_spacing_mismatch_detected(tmp_path: Path):
    img = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), affine=np.diag([1.0, 1.0, 1.0, 1.0]))
    lbl = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    lbl.get_data_dtype()
    img_path, lbl_path = tmp_path / "img.nii.gz", tmp_path / "lbl.nii.gz"
    nib.save(img, img_path)
    nib.save(lbl, lbl_path)

    report = validate_case_pair(img_path, lbl_path)
    spacing_check = next(c for c in report.checks if c.name == "spacing_match")
    assert not spacing_check.passed


def test_constant_image_flagged(tmp_path: Path):
    img = nib.Nifti1Image(np.full((4, 4, 4), 5.0, dtype=np.float32), affine=np.eye(4))
    lbl_data = np.zeros((4, 4, 4), dtype=np.float32)
    lbl_data[1, 1, 1] = 1
    lbl = nib.Nifti1Image(lbl_data, affine=np.eye(4))
    img_path, lbl_path = tmp_path / "img.nii.gz", tmp_path / "lbl.nii.gz"
    nib.save(img, img_path)
    nib.save(lbl, lbl_path)

    report = validate_case_pair(img_path, lbl_path)
    const_check = next(c for c in report.checks if c.name == "image_not_constant")
    assert not const_check.passed


def test_out_of_range_labels_detected(tmp_path: Path):
    img = nib.Nifti1Image(np.random.rand(4, 4, 4).astype(np.float32), affine=np.eye(4))
    lbl_data = np.zeros((4, 4, 4), dtype=np.float32)
    lbl_data[0, 0, 0] = 9
    lbl = nib.Nifti1Image(lbl_data, affine=np.eye(4))
    img_path, lbl_path = tmp_path / "img.nii.gz", tmp_path / "lbl.nii.gz"
    nib.save(img, img_path)
    nib.save(lbl, lbl_path)

    report = validate_case_pair(img_path, lbl_path, expected_labels={0, 1, 2})
    range_check = next(c for c in report.checks if c.name == "label_values_in_range")
    assert not range_check.passed
