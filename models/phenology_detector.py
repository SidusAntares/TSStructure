"""Date-aware episode detector trained on partially known full-view boundaries."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.phenology_boundary_audit import Episode
from utils.phenology_recovery import Candidate, project_episode


def make_supervision(dates, review):
    """Only a complete review can provide negative episode labels."""
    target = torch.full((len(dates),), 0. if review.status == 'complete' else -1.)
    bounds = torch.full((len(dates), 4, 2), float('nan'))
    for event in review.events:
        left, right = event[2]
        inside = np.flatnonzero((dates >= left) & (dates <= right))
        if not len(inside):
            distance = np.maximum(np.maximum(left - dates, dates - right), 0)
            inside = np.flatnonzero(distance == distance.min())
        target[inside] = 1.
        for i, interval in enumerate(event[:2] + event[3:]):
            if interval is not None:
                bounds[inside, i] = torch.tensor(interval)
    return target, bounds


def pad_profiles(profiles):
    size = max(len(days) for days, _ in profiles)
    width = profiles[0][1].shape[-1]
    features = torch.zeros(len(profiles), size, width + 4)
    days = torch.zeros(len(profiles), size)
    valid = torch.zeros(len(profiles), size, dtype=torch.bool)
    for i, (date, values) in enumerate(profiles):
        gap = np.diff(date)
        angle = date * (2 * np.pi / 365.25)
        channels = np.column_stack((values, np.sin(angle), np.cos(angle),
                                    np.r_[0., gap] / 30., np.r_[gap, 0.] / 30.))
        features[i, :len(date)] = torch.as_tensor(channels)
        days[i, :len(date)] = torch.as_tensor(date)
        valid[i, :len(date)] = True
    return features, valid, days


class PhenologyDetector(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        width = 32
        self.input = nn.Linear(input_dim, width)
        self.context = nn.TransformerEncoderLayer(width, 4, dim_feedforward=64, dropout=.1,
                                                   batch_first=True, activation='gelu')
        self.peak = nn.Linear(width, 1)
        self.edges = nn.Linear(width, 4)
        nn.init.zeros_(self.edges.weight)
        with torch.no_grad():
            self.edges.bias.copy_(torch.tensor([-.5, 1., -.5, 1.]))

    def forward(self, features, valid, dates):
        context = self.context(self.input(features), src_key_padding_mask=~valid)
        near_left, rise, near_right, fall = (30 * F.softplus(self.edges(context))).unbind(-1)
        enter, leave = dates - near_left, dates + near_right
        return self.peak(context).squeeze(-1), torch.stack((enter - rise, enter, leave, leave + fall), -1)


def supervision_loss(logits, boundaries, labels, intervals):
    """Combine masked, class-balanced peak BCE with interval-censored regression."""
    positive, negative = labels == 1, labels == 0
    positive_loss = (F.softplus(-logits) * positive).sum() / positive.sum().clamp_min(1)
    negative_loss = (F.softplus(logits) * negative).sum() / negative.sum().clamp_min(1)
    marked = intervals.isfinite().all(-1)
    low, high = intervals.nan_to_num().unbind(-1)
    error = (low - boundaries).relu() + (boundaries - high).relu()
    edge = F.smooth_l1_loss(error / 15, torch.zeros_like(error), reduction='none')
    return positive_loss + negative_loss + (edge * marked).sum() / marked.sum().clamp_min(1)


@torch.no_grad()
def predict_candidates(model, profiles, device):
    features, valid, days = (t.to(device) for t in pad_profiles(profiles))
    logits, boundaries = model(features, valid, days)
    output = []
    for (dates, _), prob, edges in zip(profiles, logits.sigmoid().cpu().numpy(), boundaries.cpu().numpy()):
        candidates = []
        for i, day in enumerate(dates):
            if not (0 < i < len(dates)-1 and prob[i] >= max(prob[i-1], prob[i+1])):
                continue
            a, b, d, e = edges[i]
            wave = project_episode(dates, Episode(a, b, day, d, e))
            if wave is not None:
                candidates.append(Candidate(wave, float(prob[i])))
        output.append(tuple(candidates))
    return output
