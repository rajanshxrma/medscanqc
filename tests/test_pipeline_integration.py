"""Integration layer: the QC pipeline running end to end on a real fixture
case, including the FastAPI endpoint responding correctly via TestClient."""

from __future__ import annotations

import json
import os

from fastapi.testclient import TestClient

from medscanqc.qc_pipeline import load_model, pick_device, run_case_qc


def test_run_case_qc_end_to_end_with_model(one_fixture_case, tiny_trained_checkpoint):
    _, img_path, lbl_path = one_fixture_case
    ckpt_path, _ = tiny_trained_checkpoint
    device = pick_device()
    model = load_model(ckpt_path, device)

    report = run_case_qc(img_path, lbl_path, model, device, case_id="test-case")

    assert report["case_id"] == "test-case"
    assert "metadata" in report and "image" in report["metadata"] and "label" in report["metadata"]
    assert "dataprep" in report
    assert "dicom" in report and report["dicom"]["all_passed"]
    assert "segmentation" in report
    assert 0.0 <= report["segmentation"]["dice_vs_ground_truth"] <= 1.0
    assert isinstance(report["qc_passed"], bool)


def test_run_case_qc_without_model_still_reports_checks(one_fixture_case):
    _, img_path, lbl_path = one_fixture_case
    report = run_case_qc(img_path, lbl_path, model=None, device=pick_device())
    assert report["segmentation"]["note"].startswith("no model checkpoint")
    assert report["metadata"]["image"]["all_passed"]


def test_qc_report_is_json_serializable(one_fixture_case, tiny_trained_checkpoint):
    _, img_path, lbl_path = one_fixture_case
    ckpt_path, _ = tiny_trained_checkpoint
    device = pick_device()
    model = load_model(ckpt_path, device)
    report = run_case_qc(img_path, lbl_path, model, device, case_id="serialize-me")
    json.dumps(report)  # raises if anything isn't JSON-serializable


def _make_client(fixture_dir, ckpt_path) -> TestClient:
    os.environ["MEDSCANQC_DATA_DIR"] = str(fixture_dir)
    os.environ["MEDSCANQC_CHECKPOINT"] = str(ckpt_path)
    # api.py reads these env vars and loads the model at import time, so the
    # module must be (re-)imported after the env vars are set.
    import importlib

    import medscanqc.api as api_module

    importlib.reload(api_module)
    return TestClient(api_module.app)


def test_api_health_endpoint(one_fixture_case, tiny_trained_checkpoint):
    fixture_dir = one_fixture_case[1].parent.parent
    ckpt_path, _ = tiny_trained_checkpoint
    client = _make_client(fixture_dir, ckpt_path)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_api_qc_case_endpoint_returns_full_report(one_fixture_case, tiny_trained_checkpoint):
    fixture_dir = one_fixture_case[1].parent.parent
    case_id = one_fixture_case[0]
    ckpt_path, _ = tiny_trained_checkpoint
    client = _make_client(fixture_dir, ckpt_path)

    resp = client.get(f"/qc/case/{case_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["case_id"] == case_id
    assert "segmentation" in body
    assert "dice_vs_ground_truth" in body["segmentation"]


def test_api_qc_case_404_for_unknown_case(one_fixture_case, tiny_trained_checkpoint):
    fixture_dir = one_fixture_case[1].parent.parent
    ckpt_path, _ = tiny_trained_checkpoint
    client = _make_client(fixture_dir, ckpt_path)

    resp = client.get("/qc/case/does-not-exist")
    assert resp.status_code == 404


def test_api_upload_endpoint(one_fixture_case, tiny_trained_checkpoint):
    fixture_dir = one_fixture_case[1].parent.parent
    _, img_path, _ = one_fixture_case
    ckpt_path, _ = tiny_trained_checkpoint
    client = _make_client(fixture_dir, ckpt_path)

    with open(img_path, "rb") as f:
        resp = client.post(
            "/qc/upload",
            files={"file": (img_path.name, f, "application/octet-stream")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert "segmentation" in body
    assert body["segmentation"]["note"].startswith("no ground truth")
    assert "dicom" in body


def test_api_upload_rejects_wrong_extension(one_fixture_case, tiny_trained_checkpoint):
    fixture_dir = one_fixture_case[1].parent.parent
    ckpt_path, _ = tiny_trained_checkpoint
    client = _make_client(fixture_dir, ckpt_path)

    resp = client.post(
        "/qc/upload",
        files={"file": ("not_an_image.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
