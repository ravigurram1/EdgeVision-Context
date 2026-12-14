"""Graph-Based Contextual Classroom Attention (GCCA).

Students' engagement is correlated with their surroundings: neighbours
talking, a whole row looking at a phone, the class reacting to the teacher.
GCCA treats each detected student as a graph node and lets every student's
representation attend to the students around them.

Input: node features (B, N, D), node positions (B, N, 2) in normalised image
coordinates, and an optional validity mask (B, N) for padded slots.

1. Edges connect students within ``radius`` of each other (plus self-loops);
   an edge's attention score is also biased by distance (closer = stronger).
2. Graph attention (GAT-style, multi-head) aggregates neighbour features.
3. A class-level context vector (masked mean of all nodes) is added, so each
   student also sees the overall class state.
4. Output: context-aware node features (B, N, D) with a residual connection.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class GraphContextualClassroomAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, radius: float = 0.3, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.d_head, self.radius = heads, dim // heads, radius
        self.qkv = nn.Linear(dim, 3 * dim)
        self.dist_scale = nn.Parameter(torch.tensor(5.0))
        self.class_ctx = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, d = x.shape
        if mask is None:
            mask = torch.ones(b, n, dtype=torch.bool, device=x.device)
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) / self.d_head ** 0.5               # B, H, N, N
        dist = torch.cdist(pos, pos)                                         # B, N, N
        scores = scores - self.dist_scale.abs() * dist.unsqueeze(1)
        eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)
        adj = ((dist <= self.radius) | eye) & mask.unsqueeze(1) & mask.unsqueeze(2)
        scores = scores.masked_fill(~adj.unsqueeze(1), float("-inf"))
        attn = torch.nan_to_num(torch.softmax(scores, dim=-1))               # padded rows -> 0
        agg = (self.drop(attn) @ v).transpose(1, 2).reshape(b, n, d)
        m = mask.unsqueeze(-1).to(x.dtype)
        class_vec = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        out = self.norm(x + self.out(agg) + self.class_ctx(class_vec))
        return out * m
