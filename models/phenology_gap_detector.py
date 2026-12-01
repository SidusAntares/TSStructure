"""Predict a variable number of calendar cuts between real observations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def cut_gaps(days):
    return (days[1:] + days[:-1]) / 2


def project_cuts(days, intervals):
    """Mark gaps compatible with each boundary's full-view date interval."""
    bounds = np.asarray(intervals, dtype=float).reshape(-1, 2)
    return ((days[:-1] < bounds[:, 1, None]) &
            (days[1:] > bounds[:, 0, None]))


def separate_cuts(compatible):
    """Check whether ordered boundaries can use distinct sampled gaps."""
    previous = -1
    for row in compatible:
        choices = np.flatnonzero(row[previous + 1:])
        if not len(choices):
            return False
        previous += 1 + choices[0]
    return True


class GapDetector(nn.Module):
    def __init__(self, width=32, *, calendar=True):
        super().__init__()
        self.calendar = calendar
        self.input = nn.Linear(5, width)
        self.context = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=64, dropout=.1, batch_first=True, activation='gelu')
        self.cut = nn.Linear(2 * width, 1)

    def forward(self, features, observed):
        if not self.calendar:
            features = features.clone()
            features[..., 1:3] = 0  # Calendar sine/cosine. Keep the waveform and both local gaps.
        points = self.context(self.input(features), src_key_padding_mask=~observed)
        return self.cut(torch.cat((points[:, :-1], points[:, 1:]), -1)).squeeze(-1)


def gap_loss(logits, valid, alternatives, known_count, days, peer_windows, peer_bounds,
             count_weight, peer_weight):
    probabilities = logits.sigmoid()
    supervised = alternatives.any(-1)
    # Binary likelihood that at least one compatible gap contains the boundary.
    negative_log_none = (F.softplus(logits)[:, None, :] * alternatives).sum(-1)
    positive = -torch.log((-torch.expm1(-negative_log_none)).clamp_min(1e-7))
    positive = (positive * supervised).sum() / supervised.sum().clamp_min(1)
    negative = valid & known_count[:, None] & ~alternatives.any(1)
    background = (F.softplus(logits) * negative).sum() / negative.sum().clamp_min(1)
    count = F.smooth_l1_loss((probabilities * valid).sum(-1),
                             supervised.sum(-1).to(logits.dtype), reduction='none')
    count = (count * known_count).sum() / known_count.sum().clamp_min(1)

    peer_active = peer_windows.any(-1)
    peer_probs = probabilities[:, None, :] * peer_windows
    peer_count = peer_probs.sum(-1)
    peer_days = (peer_probs * days[:, None, :]).sum(-1) / peer_count.clamp_min(1e-7)
    lower, upper = peer_bounds.unbind(-1)
    distance = ((lower - peer_days).relu() + (peer_days - upper).relu()) / 15.
    position_cost = F.smooth_l1_loss(distance, torch.zeros_like(distance), reduction='none')
    count_cost = F.smooth_l1_loss(peer_count, torch.ones_like(peer_count), reduction='none')
    peer = ((position_cost + count_cost) * peer_active).sum() / peer_active.sum().clamp_min(1)
    return positive + background + count_weight * count + peer_weight * peer
