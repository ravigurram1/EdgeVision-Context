"""Temporal Engagement Memory Attention (TEMAM).

Engagement is a state that persists and drifts over seconds, so a single frame
is a weak signal (a blink looks like disengagement). TEMAM keeps a memory of
recent frame features and attends over it.

Input: per-frame feature vectors (B, T, D) for one student.

1. A GRU summarises the sequence into hidden states h_1..h_T (the memory).
2. Multi-head attention uses the last state as the query over all states, so
   the model can recall earlier evidence (e.g. sustained gaze) when deciding.
3. A learned exponential decay bias favours recent frames while still
   allowing long-range recall.
4. Output: a fused engagement embedding (B, D) = LayerNorm(h_T + attended).
"""
from __future__ import annotations

import torch
from torch import nn


class TemporalEngagementMemoryAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.log_decay = nn.Parameter(torch.tensor(-2.0))
        self.heads = heads
        self.norm = nn.LayerNorm(dim)

    def forward(self, seq: torch.Tensor, return_weights: bool = False):
        b, t, _ = seq.shape
        memory, _ = self.gru(seq)
        query = memory[:, -1:, :]
        age = torch.arange(t - 1, -1, -1, device=seq.device, dtype=seq.dtype)   # 0 for the newest frame
        bias = -torch.exp(self.log_decay) * age                                  # (T,)
        mask = bias.view(1, 1, t).expand(b * self.heads, 1, t)
        attended, weights = self.attn(query, memory, memory, attn_mask=mask)
        out = self.norm(memory[:, -1] + attended[:, 0])
        return (out, weights[:, 0]) if return_weights else out
