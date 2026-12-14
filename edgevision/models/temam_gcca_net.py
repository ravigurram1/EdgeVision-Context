"""TEMAM-GCCA-Net style classroom engagement model.

Input: a short clip of face/upper-body crops for every student in the frame,
``clips`` of shape (B, N, T, 3, H, W), their positions ``pos`` (B, N, 2) and
an optional mask (B, N) for padded student slots.

Pipeline per clip:
  frame encoder (small CNN, shared)  ->  (B, N, T, D)
  TEMAM over time, per student       ->  (B, N, D)
  GCCA across students               ->  (B, N, D)
  classifier                         ->  (B, N, num_levels)

``num_levels`` defaults to 4 (e.g. DAiSEE: very low / low / high / very high).
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..layers import GraphContextualClassroomAttention, TemporalEngagementMemoryAttention


class FrameEncoder(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, dim), nn.AdaptiveAvgPool2d(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class TEMAMGCCANet(nn.Module):
    def __init__(self, num_levels: int = 4, dim: int = 128, heads: int = 4, radius: float = 0.3) -> None:
        super().__init__()
        self.encoder = FrameEncoder(dim)
        self.temam = TemporalEngagementMemoryAttention(dim, heads)
        self.gcca = GraphContextualClassroomAttention(dim, heads, radius)
        self.classifier = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, num_levels))

    def forward(self, clips: torch.Tensor, pos: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, t = clips.shape[:3]
        frames = self.encoder(clips.flatten(0, 2)).view(b * n, t, -1)
        student = self.temam(frames).view(b, n, -1)
        context = self.gcca(student, pos, mask)
        return self.classifier(context)
