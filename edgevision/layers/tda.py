"""Texture Degradation Attention (TDA).

Spoilage, bruising and wear show up first as *local texture change*: loss of
fine high-frequency detail, blotches, and patches whose local statistics
differ from the surrounding surface. TDA builds an explicit texture-degradation
map and uses it to re-weight the feature map.

For an input feature map X (B, C, H, W):

1. High-frequency energy: a fixed depthwise Laplacian filter gives L(X);
   |L(X)| is large where fine texture exists.
2. Local contrast: the local standard deviation of X over a k x k window.
3. Deviation from context: |X - AvgPool_large(X)|, i.e. how much a region
   differs from its wider neighbourhood.

The three cues are stacked (channel-averaged), passed through a small conv
network to produce a spatial attention map A in (0, 1), and combined with a
squeeze-and-excitation style channel gate G. Output: X + X * A * G
(residual, so the layer starts close to identity and is safe to drop into a
pretrained backbone).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


class TextureDegradationAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, local_kernel: int = 5, context_kernel: int = 15) -> None:
        super().__init__()
        if local_kernel % 2 == 0 or context_kernel % 2 == 0:
            raise ValueError("kernel sizes must be odd")
        self.local_kernel = local_kernel
        self.context_kernel = context_kernel
        self.register_buffer("laplacian", _LAPLACIAN.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 16, 7, padding=3, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        hidden = max(channels // reduction, 4)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )

    def degradation_cues(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        hf = F.conv2d(x, self.laplacian, padding=1, groups=c).abs().mean(1, keepdim=True)
        k, p = self.local_kernel, self.local_kernel // 2
        mean = F.avg_pool2d(x, k, 1, p, count_include_pad=False)
        var = F.avg_pool2d(x * x, k, 1, p, count_include_pad=False) - mean * mean
        local_std = var.clamp_min(0).sqrt().mean(1, keepdim=True)
        kc, pc = self.context_kernel, self.context_kernel // 2
        deviation = (x - F.avg_pool2d(x, kc, 1, pc, count_include_pad=False)).abs().mean(1, keepdim=True)
        return torch.cat([hf, local_std, deviation], dim=1)

    def forward(self, x: torch.Tensor, return_map: bool = False):
        spatial = torch.sigmoid(self.spatial(self.degradation_cues(x)))
        channel = torch.sigmoid(self.channel(x))
        out = x + x * spatial * channel
        return (out, spatial) if return_map else out
