"""Training-time loss: BCE + soft Dice, standard for imbalanced binary
segmentation (hippocampus foreground is a small fraction of each volume)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)

        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.dim()))
        intersection = (probs * target).sum(dim=dims)
        union = probs.sum(dim=dims) + target.sum(dim=dims)
        soft_dice = (2 * intersection + self.eps) / (union + self.eps)
        dice_loss = 1.0 - soft_dice.mean()

        return self.bce_weight * bce + self.dice_weight * dice_loss
