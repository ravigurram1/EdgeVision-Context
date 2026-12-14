"""AFR-MCSA-Net style fruit-freshness classifier.

A lightweight CNN backbone (four stages of depthwise-separable convolutions,
suited to edge devices) with:

* TDA after stage 2, where fine surface texture is still resolved;
* MC-SCAM after stage 3, where blemishes of different sizes must be compared;
* Adaptive Freshness Refinement (AFR) head: pooled descriptors from stages
  2, 3 and 4 are projected to a common size and fused with learned,
  input-dependent gates, so the classifier can lean on fine texture for
  early spoilage and on global shape and colour for late spoilage.
"""
from __future__ import annotations

from typing import List

import torch
from torch import nn

from ..layers import MultiScaleContextualSpoilageAttention, TextureDegradationAttention


def _ds_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True),
    )


class AdaptiveFreshnessRefinement(nn.Module):
    def __init__(self, in_dims: List[int], dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(c, dim) for c in in_dims])
        self.gate = nn.Sequential(nn.Linear(dim * len(in_dims), len(in_dims)), nn.Softmax(dim=-1))
        self.refine = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        z = [p(f.mean((2, 3))) for p, f in zip(self.proj, feats)]
        g = self.gate(torch.cat(z, -1))                       # B, S
        fused = (torch.stack(z, 1) * g.unsqueeze(-1)).sum(1)
        return fused + self.refine(fused)


class AFRMCSANet(nn.Module):
    def __init__(self, num_classes: int = 2, width: float = 1.0, dropout: float = 0.2) -> None:
        super().__init__()
        c = [int(round(x * width)) for x in (32, 64, 128, 256, 384)]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU6(inplace=True))
        self.stage1 = nn.Sequential(_ds_block(c[0], c[1], 2), _ds_block(c[1], c[1], 1))
        self.stage2 = nn.Sequential(_ds_block(c[1], c[2], 2), _ds_block(c[2], c[2], 1))
        self.tda = TextureDegradationAttention(c[2])
        self.stage3 = nn.Sequential(_ds_block(c[2], c[3], 2), _ds_block(c[3], c[3], 1))
        self.mcscam = MultiScaleContextualSpoilageAttention(c[3])
        self.stage4 = nn.Sequential(_ds_block(c[3], c[4], 2), _ds_block(c[4], c[4], 1))
        self.afr = AdaptiveFreshnessRefinement([c[2], c[3], c[4]], dim=256)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(self.stem(x))
        f2 = self.tda(self.stage2(x))
        f3 = self.mcscam(self.stage3(f2))
        f4 = self.stage4(f3)
        return self.head(self.afr([f2, f3, f4]))
