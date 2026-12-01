"""A residual time-aware attention layer between PSE and LTAE."""

import torch
from torch import nn


class TemporalAdapter(nn.Module):
    def __init__(self, width=128, heads=4, bottleneck=32):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.time_bias = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, heads))
        self.down = nn.Linear(width, bottleneck)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features, dates, valid=None):
        batch, steps, width = features.shape
        depth = width // self.heads
        q, k, v = self.qkv(self.norm(features)).reshape(
            batch, steps, 3, self.heads, depth).permute(2, 0, 3, 1, 4)
        days = (dates[:, :, None] - dates[:, None, :]).to(features.dtype)
        relative = days.sign() * torch.log1p(days.abs()) / 5
        bias = self.time_bias(relative.unsqueeze(-1)).permute(0, 3, 1, 2)
        scores = (q @ k.transpose(-2, -1)) * depth**-.5 + bias
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))
        context = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, steps, width)
        delta = self.up(self.activation(self.down(context)))
        if valid is not None:
            delta = delta.masked_fill(~valid.unsqueeze(-1), 0)
        return features + delta
