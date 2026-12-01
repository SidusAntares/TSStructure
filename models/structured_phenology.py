"""Score whole partitions by encoding the observations in their three peak roles."""

import torch
from torch import nn


class StructuredPhenology(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.input = nn.Linear(2, width)
        self.context = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=48, dropout=.1, batch_first=True, activation='gelu')
        self.score = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, values, observed, roles, peaks):
        count = observed.sum(dim=1, keepdim=True)
        progress = torch.arange(values.shape[1], device=values.device) / (count - 1).clamp_min(1)
        encoded = self.context(self.input(torch.stack((values, progress), dim=-1)),
                               src_key_padding_mask=~observed)
        empty = torch.zeros_like(encoded[:, :1])
        prefix = torch.cat((empty, (encoded * observed[..., None]).cumsum(dim=1)), dim=1)
        batch = torch.arange(len(values), device=values.device)[:, None, None, None]
        start, end = roles.unbind(-1)
        pooled = (prefix[batch, end] - prefix[batch, start]) / (end - start).clamp_min(1)[..., None]
        peak_scores = self.score(pooled.flatten(-2)).squeeze(-1)
        return (peak_scores * peaks).sum(-1) / peaks.sum(-1).clamp_min(1)
