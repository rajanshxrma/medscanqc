from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pytest
import torch

from medscanqc.config import FOREGROUND_LABELS  # noqa: E402
from medscanqc.dataset import find_cases  # noqa: E402
from medscanqc.losses import DiceBCELoss  # noqa: E402
from medscanqc.unet import UNet3D  # noqa: E402

FIXTURE_DIR = REPO_ROOT / "data" / "fixture"


@pytest.fixture(scope="session")
def fixture_cases():
    cases = find_cases(FIXTURE_DIR / "imagesTr", FIXTURE_DIR / "labelsTr")
    assert len(cases) >= 4, "fixture dataset missing; run scripts/make_fixture.py"
    return cases


@pytest.fixture(scope="session")
def one_fixture_case(fixture_cases):
    return fixture_cases[0]


@pytest.fixture(scope="session")
def tiny_trained_checkpoint(tmp_path_factory, fixture_cases):
    """Train a few epochs on the fixture set so integration/sanity tests
    exercise a real (if tiny) trained model, not a mock."""
    from medscanqc.dataset import HippocampusDataset
    from torch.utils.data import DataLoader

    torch.manual_seed(0)
    train_cases = fixture_cases[:-2]
    ds = HippocampusDataset(train_cases)
    loader = DataLoader(ds, batch_size=2, shuffle=True)

    model = UNet3D()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = DiceBCELoss()

    for _ in range(3):
        for img, lbl, _ in loader:
            opt.zero_grad()
            loss = loss_fn(model(img), lbl)
            loss.backward()
            opt.step()

    out_dir = tmp_path_factory.mktemp("ckpt")
    ckpt_path = out_dir / "tiny.pt"
    torch.save({"model_state_dict": model.state_dict(), "history": []}, ckpt_path)

    split_path = out_dir / "split.json"
    import json

    split_path.write_text(
        json.dumps(
            {
                "train_case_ids": [c[0] for c in train_cases],
                "eval_case_ids": [c[0] for c in fixture_cases[-2:]],
                "seed": 0,
            }
        )
    )
    return ckpt_path, split_path
