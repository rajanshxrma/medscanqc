"""A small 3D U-Net for binary hippocampus segmentation.

Kept deliberately small (base width 16, 3 downsampling levels) because the
Task04_Hippocampus volumes are tiny (<=43x59x47 voxels padded to 48x64x48) --
a large U-Net would just overfit 260 cases and waste CI time. See README,
How It Works, for the sizing rationale.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.InstanceNorm3d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.InstanceNorm3d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_width: int = 16):
        super().__init__()
        w = base_width

        self.enc1 = _conv_block(in_channels, w)
        self.enc2 = _conv_block(w, w * 2)
        self.enc3 = _conv_block(w * 2, w * 4)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = _conv_block(w * 4, w * 8)

        self.up3 = nn.ConvTranspose3d(w * 8, w * 4, kernel_size=2, stride=2)
        self.dec3 = _conv_block(w * 8, w * 4)
        self.up2 = nn.ConvTranspose3d(w * 4, w * 2, kernel_size=2, stride=2)
        self.dec2 = _conv_block(w * 4, w * 2)
        self.up1 = nn.ConvTranspose3d(w * 2, w, kernel_size=2, stride=2)
        self.dec1 = _conv_block(w * 2, w)

        self.out_conv = nn.Conv3d(w, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out_conv(d1)  # logits, shape (B, out_channels, D, H, W)
