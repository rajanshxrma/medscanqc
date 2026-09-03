# MedScanQC

A DICOM/NIfTI segmentation QC pipeline: a real PyTorch U-Net trained on a public
hippocampus-MRI segmentation dataset, wrapped in the metadata-validation and
dataset-prep checks a medical imaging QC tool actually needs, served through a
FastAPI endpoint that returns a full QC report per case.

## Why This Exists

Most portfolio segmentation projects stop at "trained a U-Net, here's a Dice
score." That's not what a QC pipeline for a clinical/research imaging team
screens for. Before a segmentation model's output is trustworthy, someone
has to check: is the input file's metadata even sane (real spacing, no
corrupt header, no NaN voxels)? Does the image/label pair actually line up?
Is the model's prediction on this case something to trust, or something to
flag for human review?

MedScanQC builds that whole loop for real: real public data, a real trained
baseline, real per-case Dice with an honest look at where it fails, and a
QC-report API that a downstream tool could actually call.

## Data

**Source**: [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
(MSD), Task04_Hippocampus. Left/right hippocampus segmentation from T1 MRI,
contributed by Vanderbilt University Medical Center. **License: CC-BY-SA
4.0** — genuinely free, no account or license gate. Verified downloadable
at build time from the same S3 mirror MONAI's `DecathlonDataset` uses:
`https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar`
(~28MB tar, 260 labeled training volumes + 130 unlabeled test volumes).

**Format note, stated plainly**: MSD ships NIfTI, not native DICOM — this is
true of nearly every MSD task and most public segmentation benchmarks. NIfTI
is used as the training-data format here, which the project spec calls out
as an acceptable, honest substitution. To still exercise **real** DICOM
metadata handling (the format a clinical imaging pipeline actually has to
validate), `medscanqc.dicom_meta` converts NIfTI volumes into real,
spec-valid single-frame DICOM files with pydicom — genuine tags
(`SOPClassUID`, `StudyInstanceUID`, `PixelSpacing`, `ImageOrientationPatient`,
etc.), genuine voxel geometry pulled from the source NIfTI header, written
with `pydicom.dataset.FileDataset`. The "study" behind them is synthetic
(there's no real patient or scanner) — that's stated here and in the code,
not hidden. The DICOM validation path (`validate_dicom_series`) runs against
these converted files in tests and in the `/qc/case` and `/qc/upload` API
endpoints.

**Labels**: `0` = background, `1` = Anterior hippocampus, `2` = Posterior
hippocampus. The baseline model merges `1`+`2` into a single foreground
class (binary segmentation) — see Limitations for why.

**What's committed vs. downloaded**: `data/fixture/` (8 real cases, ~670KB)
is committed to the repo so tests, CI, and a `pytest` run out of a fresh
clone all work without depending on the full dataset staying downloadable.
The full 260-case set is downloaded on demand by `scripts/download_data.py`
into `data/raw/` (gitignored) for the full-scale training run this README's
numbers come from.

## Quickstart

```bash
git clone https://github.com/rajanshxrma/medscanqc.git
cd medscanqc
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run the test suite against the committed fixture data (no download needed)
pytest tests/ -v

# full pipeline: download the real dataset, train, evaluate
python scripts/download_data.py
python scripts/train.py --epochs 25 --n-eval 60
python scripts/evaluate.py

# serve the QC API
uvicorn medscanqc.api:app --reload
curl http://localhost:8000/health
curl http://localhost:8000/qc/case/hippocampus_001
```

Or with Docker (runs against the committed fixture data, no download step):

```bash
docker build -t medscanqc .
docker run -p 8000:8000 medscanqc
```

## Results

Full numbers are in [`results/report.json`](results/report.json), written by
`scripts/evaluate.py`. Every number below traces to that file.

**Dataset**: Task04_Hippocampus (full) — 200 cases trained on, 60 held out for evaluation (never seen during training). Task: Task04_Hippocampus binary foreground segmentation (Anterior+Posterior merged).

| Metric | Value |
|---|---|
| Mean Dice (eval set) | 0.9063 |
| Median Dice | 0.9143 |
| Std Dice | 0.0281 |
| Min Dice | 0.7896 |
| Max Dice | 0.9394 |


### Honest error analysis

Worst 5 cases by Dice on the eval set:

| Case | Dice | Foreground voxels (ground truth) | Surface voxel fraction |
|---|---|---|---|
| hippocampus_330 | 0.7896 | 3997 | 0.4056 |
| hippocampus_042 | 0.8337 | 3847 | 0.3871 |
| hippocampus_280 | 0.8464 | 2613 | 0.4573 |
| hippocampus_298 | 0.858 | 2857 | 0.4428 |
| hippocampus_257 | 0.8618 | 2863 | 0.4516 |

**Correlation of case-level features with Dice** (Pearson r, across all 60 eval cases):

| Feature | r |
|---|---|
| foreground_voxels (structure size) | 0.175 |
| image_contrast_std | 0.214 |
| surface_voxel_fraction (boundary-to-volume ratio) | -0.532 |

**Hypothesis**: Of the case-level features tested, surface_voxel_fraction (the fraction of ground-truth foreground voxels sitting on the structure's boundary, i.e. foreground with >=1 background 6-neighbor) correlates most strongly with Dice (Pearson r=-0.532 across all 60 eval cases), well above foreground_voxels (r=0.175) or image_contrast_std (r=0.214). Hippocampus volume alone is a weak predictor of case difficulty; a higher boundary-to-volume ratio -- a thinner or more irregularly-shaped structure with less solid interior -- is a better one. That matches the mechanics of Dice on small structures: Dice's numerator/denominator are both dominated by boundary voxels when the interior is small relative to the surface, so the same absolute number of boundary misclassifications costs more Dice on a high-surface-fraction case than a low-surface-fraction one.


### Sanity check

| | Mean Dice |
|---|---|
| Untrained random-weight model | 0.0364 |
| Trained model | 0.9063 |

The trained model clearly beats the random-weight baseline on the same eval set — confirming training actually learned the segmentation task, not just memorized a shortcut.


### QC check breakdown

Every eval case was run through the full metadata + dataprep + DICOM QC pipeline (`qc_pipeline.run_case_qc`) before scoring:

- **60 / 60** cases passed all QC checks
- **0** cases failed at least one check
- Check failure breakdown: `{}`


## How It Works

```
NIfTI (image, label) pair
        |
        v
+-------------------+     +----------------------+
| nifti_meta.py      |     | dataprep.py           |
| header/shape/NaN    |     | shape+spacing match,   |
| checks              |     | label range, non-empty|
+-------------------+     +----------------------+
        |                           |
        +-------------+-------------+
                      v
            +--------------------+
            | dicom_meta.py       |   (converts volume -> real DICOM
            | pydicom validation   |    series, validates with pydicom)
            +--------------------+
                      |
                      v
            +--------------------+
            | UNet3D (unet.py)    |   3-level 3D U-Net, base width 16
            | -> foreground mask   |   trained with Dice+BCE loss
            +--------------------+
                      |
                      v
            +--------------------+
            | qc_pipeline.py       |   combines all of the above into
            | run_case_qc()         |   one JSON QC report
            +--------------------+
                      |
                      v
            +--------------------+
            | api.py (FastAPI)     |   GET  /qc/case/{id}
            |                       |   POST /qc/upload
            +--------------------+
```

- **Model**: a small 3D U-Net (`medscanqc/unet.py`) — 3 downsampling levels,
  base width 16, ~1.4M parameters. Sized deliberately small: the padded
  input volume is only 48x64x48 voxels, so a larger network would just
  overfit 260 cases.
- **Preprocessing**: each volume is center-padded/cropped to a fixed
  `(48, 64, 48)` shape (the real max case shape is 43x59x47) and z-score
  normalized on nonzero voxels.
- **Loss**: combined soft-Dice + BCE (`medscanqc/losses.py`), standard for
  imbalanced binary segmentation where foreground is a small fraction of
  the volume.
- **Training**: `scripts/train.py` — Adam, lr=1e-3, batch size 4, on
  Apple MPS (falls back to CUDA, then CPU). Deterministic train/eval split
  via a fixed seed, written to `checkpoints/split.json`.
- **Evaluation**: `scripts/evaluate.py` computes per-case Dice, runs every
  QC check on every eval case, computes a from-scratch random-model Dice
  baseline (the sanity check), and writes everything to
  `results/report.json`.
- **QC API**: `medscanqc/qc_pipeline.py::run_case_qc()` is the single
  function both `evaluate.py`-style batch reporting and the live FastAPI
  endpoints call — one code path, so the report a batch eval produces and
  the report the API returns can't silently drift apart.

## Limitations & Roadmap

- **Binary, not 3-class, segmentation.** The baseline merges Anterior +
  Posterior hippocampus into one foreground class. A real clinical tool
  would need the 3-class distinction; the current model doesn't attempt it.
  Roadmap: multi-class output head + per-class Dice.
- **Small dataset, small model, single random seed.** 260 total labeled
  cases, no k-fold cross-validation, one training run. Dice numbers here
  are a real baseline, not a claim of SOTA performance — MSD Task04
  leaderboard entries reach mid-0.80s to high-0.80s Dice with much larger
  models, more data augmentation, and ensembling.
- **No data augmentation.** Training uses raw (normalized) volumes only.
  Random flips/rotations/intensity jitter would likely close some of the
  gap to leaderboard numbers and reduce the small-structure error mode
  documented above.
- **Synthetic DICOM, not real clinical DICOM.** The DICOM validation path
  is real pydicom code running on real (converted) DICOM files, but those
  files were synthesized from NIfTI, not sourced from an actual scanner or
  PACS. A production version of this tool would need to be validated
  against real, heterogeneous DICOM from multiple vendors/scanners.
- **CI trains on a 6-case fixture subset**, not the full 260-case dataset
  (the same CI-vs-full-eval split used elsewhere in this portfolio) — CI
  is a correctness/regression check on the pipeline, not a reproduction of
  the full-scale Results numbers above.
- **No uncertainty calibration.** The `/qc/upload` endpoint's "confidence"
  signal is `mean(|sigmoid(logit) - 0.5| * 2)` — a simple margin-from-decision-
  boundary measure, not a calibrated uncertainty estimate (e.g. MC dropout
  or deep ensembles). Roadmap item if this pipeline needs to flag
  low-confidence cases for review in practice.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest tests/ -v                 # unit + integration + sanity, ~30 tests
python scripts/make_fixture.py   # regenerate data/fixture/ from data/raw/
```

Project layout:

```
src/medscanqc/
  nifti_meta.py     unit-tested NIfTI header validation
  dicom_meta.py      NIfTI->DICOM conversion + pydicom validation
  dataprep.py         image/label pair sanity checks
  dice.py               isolated Dice-score math
  dataset.py            NIfTI loading, padding, normalization
  unet.py                 3D U-Net model
  losses.py               Dice+BCE training loss
  qc_pipeline.py          ties everything into one QC report
  api.py                    FastAPI service
scripts/
  download_data.py   downloads + extracts the full MSD Task04 dataset
  make_fixture.py      copies a small subset into data/fixture/
  train.py                trains the U-Net, writes a checkpoint + split
  evaluate.py              runs eval, writes results/report.json
tests/
  test_dice.py, test_nifti_meta.py, test_dicom_meta.py, test_dataprep.py   (unit)
  test_pipeline_integration.py                                              (integration, incl. FastAPI TestClient)
  test_sanity.py                                                            (random-vs-trained Dice sanity check)
```

## License

MIT (code, this repository). The underlying Task04_Hippocampus dataset
(`data/fixture/`) is CC-BY-SA 4.0 per the Medical Segmentation Decathlon —
see `data/fixture/imagesTr` / `labelsTr` provenance above.
