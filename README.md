# MedScanQC

MedScanQC reports file and image–label quality checks for hippocampus MRI. A FastAPI service can add a 3D U-Net segmentation summary when a checkpoint is available. The model and data checks are a research baseline for public benchmark data.

## Inspect a case without training

Run from the repository root with Python 3.10 or newer. The checkout includes eight labeled NIfTI cases.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
PYTHONPATH=src MEDSCANQC_DATA_DIR=data/fixture uvicorn medscanqc.api:app
```

In another terminal, request a fixture case or submit just its image for inspection.

```bash
curl http://localhost:8000/health
curl http://localhost:8000/qc/case/hippocampus_001
curl -F file=@data/fixture/imagesTr/hippocampus_001.nii.gz http://localhost:8000/qc/upload
```

| Request | What the response contains |
|---|---|
| `GET /health` | Device, configured data directory, checkpoint status |
| `GET /qc/case/{id}` | NIfTI, image–label and DICOM checks, plus Dice when a checkpoint is loaded |
| `POST /qc/upload` | Checks for one `.nii` or `.nii.gz` image, plus a prediction summary when a checkpoint is loaded |

The service reads `MEDSCANQC_DATA_DIR` and `MEDSCANQC_CHECKPOINT` at startup. Without a checkpoint, it returns the QC checks alone. For an unlabeled upload, the model summary uses the mean distance of voxel probabilities from 0.5, rescaled to 0–1. It is an uncalibrated confidence measure. [API implementation](src/medscanqc/api.py)

The [Docker image](Dockerfile) serves the same fixture checks by default.

```bash
docker build -t medscanqc .
docker run -p 8000:8000 medscanqc
```

## What a failed check means

The [shape-mismatch test](tests/test_dataprep.py) pairs a 4×4×4 image with a 5×5×5 label. The `shape_match` check fails and the pair's aggregate status is false. The API reports check status separately from segmentation and may still attempt inference with a loaded model. The application also checks NIfTI dimensions, spacing, non-finite voxels, and expected label values. [NIfTI checks](src/medscanqc/nifti_meta.py) · [Case report](src/medscanqc/qc_pipeline.py)

For its DICOM checks the service converts the NIfTI volume into a temporary single-frame DICOM series using pydicom. Tests cover this conversion with synthetic study metadata. The source data are NIfTI, and scanner or PACS interoperability is outside the validated scope. [DICOM checks](src/medscanqc/dicom_meta.py)

## Train and score binary hippocampus masks

[Medical Segmentation Decathlon](http://medicaldecathlon.com/) Task04_Hippocampus was contributed by Vanderbilt University Medical Center. The [MONAI mirror](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar) supplies 260 labeled MRI volumes. The baseline combines the anterior and posterior labels into one foreground class, then trains a [3D U-Net](src/medscanqc/unet.py) with Dice and binary cross-entropy loss on padded, normalized volumes.

```bash
python scripts/download_data.py
python scripts/train.py --epochs 25 --n-eval 60
python scripts/evaluate.py
```

Training writes `checkpoints/unet3d.pt` and the split to `checkpoints/split.json`. Start the API again after training to load the default checkpoint. The CLI evaluator writes [`results/report.json`](results/report.json) and records NIfTI and image–label QC alongside Dice. The DICOM conversion checks run in the service and fixture tests.

The recorded split used 200 training and 60 held-out cases. Mean Dice was 0.9063, versus 0.0364 for random weights on the same cases. All 60 passed the batch QC checks, including the lowest-scoring case (`hippocampus_330`, Dice 0.7896). Boundary-voxel fraction had the strongest correlation with lower Dice among the measured features (Pearson `r = −0.532`). The evaluation covers one split and a merged foreground mask.

Code is [MIT licensed](LICENSE). The [bundled Task04 fixture](data/fixture) retains the dataset's [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/).

Found this useful? A star helps other people find the project.
