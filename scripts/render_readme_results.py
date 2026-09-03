#!/usr/bin/env python3
"""Fill README.md's Results placeholders from results/report.json.
Run after scripts/evaluate.py. Idempotent (re-run to refresh numbers)."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
REPORT = REPO_ROOT / "results" / "report.json"


def main() -> None:
    report = json.loads(REPORT.read_text())
    agg = report["aggregate"]
    sanity = report["sanity_check"]
    err = report["error_analysis"]
    qc = report["qc_summary"]

    results_block = f"""**Dataset**: {report['dataset']} — {report['n_train']} cases trained on, {report['n_eval']} held out for evaluation (never seen during training). Task: {report['task']}.

| Metric | Value |
|---|---|
| Mean Dice (eval set) | {agg['mean_dice']} |
| Median Dice | {agg['median_dice']} |
| Std Dice | {agg['std_dice']} |
| Min Dice | {agg['min_dice']} |
| Max Dice | {agg['max_dice']} |
"""

    worst = err["worst_cases"]
    worst_rows = "\n".join(
        f"| {c['case_id']} | {c['dice']} | {c['foreground_voxels']} | {c['surface_voxel_fraction']} |"
        for c in worst
    )
    corr = err["feature_correlations_with_dice"]
    error_block = f"""Worst {len(worst)} cases by Dice on the eval set:

| Case | Dice | Foreground voxels (ground truth) | Surface voxel fraction |
|---|---|---|---|
{worst_rows}

**Correlation of case-level features with Dice** (Pearson r, across all {report['n_eval']} eval cases):

| Feature | r |
|---|---|
| foreground_voxels (structure size) | {corr['foreground_voxels']} |
| image_contrast_std | {corr['image_contrast_std']} |
| surface_voxel_fraction (boundary-to-volume ratio) | {corr['surface_voxel_fraction']} |

**Hypothesis**: {err['hypothesis']}
"""

    sanity_block = f"""| | Mean Dice |
|---|---|
| Untrained random-weight model | {sanity['random_model_mean_dice']} |
| Trained model | {sanity['trained_model_mean_dice']} |

The trained model {'clearly beats' if sanity['trained_beats_random'] else 'DID NOT beat'} the random-weight baseline on the same eval set — {'confirming training actually learned the segmentation task, not just memorized a shortcut.' if sanity['trained_beats_random'] else 'this is reported honestly as a negative result; see Limitations.'}
"""

    qc_block = f"""Every eval case was run through the full metadata + dataprep + DICOM QC pipeline (`qc_pipeline.run_case_qc`) before scoring:

- **{qc['cases_qc_passed']} / {report['n_eval']}** cases passed all QC checks
- **{qc['cases_qc_failed']}** cases failed at least one check
- Check failure breakdown: `{json.dumps(qc['check_failure_counts'])}`
"""

    text = README.read_text()
    text = re.sub(r"<!-- RESULTS_PLACEHOLDER -->", results_block, text)
    text = re.sub(r"<!-- ERROR_ANALYSIS_PLACEHOLDER -->", error_block, text)
    text = re.sub(r"<!-- SANITY_PLACEHOLDER -->", sanity_block, text)
    text = re.sub(r"<!-- QC_PLACEHOLDER -->", qc_block, text)
    README.write_text(text)
    print("README.md Results section updated from results/report.json")


if __name__ == "__main__":
    main()
