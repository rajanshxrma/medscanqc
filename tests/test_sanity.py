"""Sanity layer: an untrained/random model should score near-zero Dice on
real cases, and the (tiny, fixture-trained) model should clearly beat it.
This is the same check `scripts/evaluate.py` runs at full scale and records
under "sanity_check" in results/report.json.
"""

from __future__ import annotations

import numpy as np
import torch

from medscanqc.dataset import load_case
from medscanqc.dice import dice_score
from medscanqc.unet import UNet3D


@torch.no_grad()
def _predict_mask(model: UNet3D, img: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    probs = torch.sigmoid(model(x)).numpy()[0, 0]
    return (probs >= 0.5).astype(np.float32)


def test_random_untrained_model_scores_low_dice(fixture_cases):
    torch.manual_seed(42)
    random_model = UNet3D()
    random_model.eval()

    dices = []
    for case_id, img_path, lbl_path in fixture_cases:
        img, lbl = load_case(img_path, lbl_path)
        pred = _predict_mask(random_model, img)
        dices.append(dice_score(pred, lbl))

    mean_dice = float(np.mean(dices))
    # Hippocampus foreground is a small fraction of the padded volume, so an
    # untrained model (which tends to predict mostly-empty or mostly-full
    # masks depending on init) should not accidentally achieve strong Dice.
    assert mean_dice < 0.5, f"untrained model scored suspiciously high mean Dice={mean_dice:.3f}"


def test_trained_model_beats_random_baseline(fixture_cases, tiny_trained_checkpoint):
    ckpt_path, split_path = tiny_trained_checkpoint

    trained_model = UNet3D()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    trained_model.load_state_dict(ckpt["model_state_dict"])
    trained_model.eval()

    torch.manual_seed(123)
    random_model = UNet3D()
    random_model.eval()

    trained_dices, random_dices = [], []
    for case_id, img_path, lbl_path in fixture_cases:
        img, lbl = load_case(img_path, lbl_path)
        trained_dices.append(dice_score(_predict_mask(trained_model, img), lbl))
        random_dices.append(dice_score(_predict_mask(random_model, img), lbl))

    trained_mean = float(np.mean(trained_dices))
    random_mean = float(np.mean(random_dices))

    # Report honestly either way: this assertion is the sanity gate itself.
    assert trained_mean > random_mean, (
        f"trained model (mean Dice={trained_mean:.3f}) did not beat the random "
        f"baseline (mean Dice={random_mean:.3f}) even on the training-adjacent "
        f"fixture set -- something is wrong with training, not just generalization."
    )
