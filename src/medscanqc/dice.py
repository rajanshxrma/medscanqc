"""Dice score math, kept isolated from I/O and torch model code so it's
trivially unit-testable."""

from __future__ import annotations

import numpy as np


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Binary Dice coefficient between two boolean/0-1 arrays of equal shape.

    Dice = 2*|P ∩ T| / (|P| + |T|)

    Special case: if both pred and target are entirely empty (no foreground
    voxels in either), Dice is defined as 1.0 (a correct "nothing here"
    prediction), not 0/0 -> NaN.
    """
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred={pred.shape} target={target.shape}")

    pred_sum = pred.sum()
    target_sum = target.sum()
    if pred_sum == 0 and target_sum == 0:
        return 1.0

    intersection = np.logical_and(pred, target).sum()
    return float((2.0 * intersection + eps) / (pred_sum + target_sum + eps))


def multiclass_dice(pred: np.ndarray, target: np.ndarray, num_classes: int) -> dict[int, float]:
    """Per-class Dice for a multi-class integer label map, class 0 (background)
    included so callers can see it explicitly, but typically excluded from
    aggregate reporting."""
    out = {}
    for c in range(num_classes):
        out[c] = dice_score(pred == c, target == c)
    return out
