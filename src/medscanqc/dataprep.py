"""Dataset-prep sanity checks: is this image/label pair safe to train/eval on."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from medscanqc.nifti_meta import CheckResult


@dataclass
class CasePrepReport:
    case_id: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "all_passed": self.all_passed,
            "checks": [c.__dict__ for c in self.checks],
        }


def validate_case_pair(
    image_path: str | Path,
    label_path: str | Path,
    expected_labels: set[int] = frozenset({0, 1, 2}),
    case_id: str | None = None,
) -> CasePrepReport:
    """Sanity-check an (image, label) pair before it enters training/eval.

    Checks:
      - both files load
      - image and label array shapes match voxel-for-voxel
      - image and label voxel spacing matches (within floating point tolerance)
      - label values fall within `expected_labels`
      - label is not entirely background (empty annotation)
      - image is not constant (a flat/corrupt scan)
    """
    image_path, label_path = Path(image_path), Path(label_path)
    cid = case_id or image_path.stem.replace(".nii", "")
    report = CasePrepReport(case_id=cid)

    try:
        img = nib.load(str(image_path))
        lbl = nib.load(str(label_path))
    except Exception as exc:  # noqa: BLE001
        report.checks.append(CheckResult("both_files_load", False, str(exc)))
        return report
    report.checks.append(CheckResult("both_files_load", True, "image and label loaded"))

    shape_match = img.shape == lbl.shape
    report.checks.append(
        CheckResult("shape_match", shape_match, f"image={img.shape} label={lbl.shape}")
    )

    img_zooms = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])
    lbl_zooms = tuple(round(float(z), 3) for z in lbl.header.get_zooms()[:3])
    spacing_match = img_zooms == lbl_zooms
    report.checks.append(
        CheckResult(
            "spacing_match",
            spacing_match,
            f"image_zooms={img_zooms} label_zooms={lbl_zooms}",
        )
    )

    lbl_data = np.asarray(lbl.dataobj)
    present = set(int(v) for v in np.unique(lbl_data))
    labels_ok = present.issubset(expected_labels)
    report.checks.append(
        CheckResult(
            "label_values_in_range",
            labels_ok,
            f"present={sorted(present)} expected_subset_of={sorted(expected_labels)}",
        )
    )

    has_foreground = bool(len(present - {0}) > 0)
    report.checks.append(
        CheckResult(
            "label_has_foreground",
            has_foreground,
            "label has at least one foreground voxel" if has_foreground else "label is all background",
        )
    )

    img_data = np.asarray(img.dataobj)
    not_constant = bool(np.nanstd(img_data) > 0)
    report.checks.append(
        CheckResult(
            "image_not_constant",
            not_constant,
            f"std={float(np.nanstd(img_data)):.6g}",
        )
    )

    return report
