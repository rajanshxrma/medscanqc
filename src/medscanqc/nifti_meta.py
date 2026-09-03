"""NIfTI header/metadata validation.

The training data for this project ships as NIfTI volumes (see README, Data).
These checks are the "is this file safe to feed into the pipeline" gate that
would run before any image touches the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class NiftiMetaReport:
    path: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "all_passed": self.all_passed,
            "checks": [c.__dict__ for c in self.checks],
        }


def validate_nifti_header(path: str | Path) -> NiftiMetaReport:
    """Run real structural checks on a NIfTI file's header + data.

    Checks:
      - file loads and has a readable header (not corrupt)
      - array is exactly 3D (single-channel volume, no stray 4th dim)
      - voxel spacing (zooms) is positive and finite on every axis
      - affine matrix is invertible (non-degenerate orientation)
      - no NaN/Inf voxel values
    """
    path = Path(path)
    report = NiftiMetaReport(path=str(path))

    try:
        img = nib.load(str(path))
    except Exception as exc:  # noqa: BLE001 - we want to report *any* load failure
        report.checks.append(
            CheckResult("file_loads", False, f"failed to load NIfTI file: {exc}")
        )
        return report

    report.checks.append(CheckResult("file_loads", True, "header parsed"))

    shape = img.shape
    is_3d = len(shape) == 3
    report.checks.append(
        CheckResult(
            "is_3d_volume",
            is_3d,
            f"shape={shape}" if is_3d else f"expected 3 dims, got shape={shape}",
        )
    )

    zooms = img.header.get_zooms()
    zooms_ok = len(zooms) >= 3 and all(
        np.isfinite(z) and z > 0 for z in zooms[:3]
    )
    report.checks.append(
        CheckResult(
            "spacing_positive_finite",
            zooms_ok,
            f"zooms={tuple(round(float(z), 4) for z in zooms)}",
        )
    )

    affine = img.affine
    det = float(np.linalg.det(affine[:3, :3]))
    affine_ok = np.isfinite(det) and abs(det) > 1e-8
    report.checks.append(
        CheckResult(
            "affine_non_degenerate",
            affine_ok,
            f"det(affine[:3,:3])={det:.6g}",
        )
    )

    try:
        data = np.asarray(img.dataobj)
        finite_ok = bool(np.all(np.isfinite(data)))
    except Exception as exc:  # noqa: BLE001
        finite_ok = False
        data = None
        report.checks.append(
            CheckResult("no_nan_inf_voxels", False, f"failed to read voxel data: {exc}")
        )
    else:
        report.checks.append(
            CheckResult(
                "no_nan_inf_voxels",
                finite_ok,
                "all voxel values finite" if finite_ok else "found NaN/Inf voxels",
            )
        )

    return report


def validate_label_map(path: str | Path, expected_labels: set[int]) -> NiftiMetaReport:
    """Validate a segmentation label NIfTI: integer-valued, values within
    `expected_labels`, and not entirely background (a QC signal for an
    empty/corrupt annotation)."""
    report = validate_nifti_header(path)
    if not report.all_passed:
        return report

    img = nib.load(str(path))
    data = np.asarray(img.dataobj)

    is_integer_valued = bool(np.all(np.equal(np.mod(data, 1), 0)))
    report.checks.append(
        CheckResult(
            "label_values_integer",
            is_integer_valued,
            "all voxel values are whole numbers" if is_integer_valued else "found fractional label values",
        )
    )

    present = set(int(v) for v in np.unique(data))
    within_range = present.issubset(expected_labels)
    report.checks.append(
        CheckResult(
            "label_values_in_expected_set",
            within_range,
            f"present={sorted(present)} expected_subset_of={sorted(expected_labels)}",
        )
    )

    has_foreground = bool(len(present - {0}) > 0)
    report.checks.append(
        CheckResult(
            "label_has_foreground",
            has_foreground,
            "at least one non-background voxel" if has_foreground else "label map is entirely background",
        )
    )

    return report
