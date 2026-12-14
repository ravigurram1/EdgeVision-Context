"""Multi-Scale Contextual Spoilage Attention Mechanism (MC-SCAM).

Spoiled regions range from pin-point mould to large soft patches, so one
receptive field is not enough. MC-SCAM looks at the feature map at several
scales at once and lets the network decide, per location, which scale matters.

1. Parallel depthwise-separable branches with dilation rates (1, 2, 4, 8)
   capture local to wide context cheaply (edge friendly).
2. A global-context branch (global average pool, broadcast back).
3. Scale selection: a 1x1 conv over the concatenated branches predicts a
   softmax weight per branch per pixel; the branches are fused as a weighted
   sum (selective-kernel style).
4. The fused context produces a spatial-channel attention map that gates the
   input, with a residual connection.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class _DSConv(nn.Sequential):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )


class MultiScaleContextualSpoilageAttention(nn.Module):
    def __init__(self, channels: int, dilations: Sequence[int] = (1, 2, 4, 8)) -> None:
        super().__init__()
        self.branches = nn.ModuleList([_DSConv(channels, d) for d in dilations])
        self.global_ctx = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))
        n = len(dilations) + 1
        self.n_scales = n
        self.selector = nn.Conv2d(channels * n, n, 1)
        self.gate = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, return_scale_weights: bool = False):
        h, w = x.shape[-2:]
        feats = [b(x) for b in self.branches]
        feats.append(self.global_ctx(x).expand(-1, -1, h, w))
        stacked = torch.stack(feats, dim=1)                      # B, S, C, H, W
        weights = torch.softmax(self.selector(torch.cat(feats, 1)), dim=1)  # B, S, H, W
        fused = (stacked * weights.unsqueeze(2)).sum(1)          # B, C, H, W
        out = x + x * self.gate(fused)
        return (out, weights) if return_scale_weights else out
