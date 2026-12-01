"""Frozen-PSE candidate cuts for the TimeMatch observation-sampling study."""

from copy import deepcopy
import hashlib

import numpy as np
import torch

from utils.segment_structure import segment_pelt
from utils.source_segment_refinement import calendar_batch, calendar_cuts


CUT_POLICIES = ('view', 'fixed_sample', 'full', 'consensus')
CONSENSUS_DRAWS = 5
CONSENSUS_RADIUS_DAYS = 7.
CONSENSUS_MIN_VOTES = 3


def sample_indices(count, size, seed, parcel, *, draw=0, purpose='anchor'):
    """Sample without replacement under a stable seed, parcel and draw key."""
    if count <= size:
        return list(range(count))
    prefix = f'{seed}:{purpose}:{parcel}:{draw}:'.encode('utf-8')

    def priority(index):
        return hashlib.blake2b(prefix + str(index).encode('ascii'), digest_size=16).digest()

    return sorted(sorted(range(count), key=priority)[:size])


def consensus_cuts(draws, radius=CONSENSUS_RADIUS_DAYS, minimum=CONSENSUS_MIN_VOTES):
    """Choose calendar cuts supported by distinct draws within a date radius."""
    remaining = [list(map(float, cuts)) for cuts in draws]
    chosen = []
    while sum(bool(cuts) for cuts in remaining) >= minimum:
        days = sorted({day for cuts in remaining for day in cuts})
        # A neighborhood may be supported only between two observed votes.
        centers = set(days)
        centers.update((a + b) / 2 for i, a in enumerate(days) for b in days[i + 1:] if b - a <= 2 * radius)
        best = None
        for center in centers:
            nearest = [min(cuts, key=lambda day: (abs(day - center), day)) for cuts in remaining if cuts]
            votes = [day for day in nearest if abs(day - center) <= radius]
            if len(votes) < minimum:
                continue
            score = (-len(votes), sum(abs(day - center) for day in votes), center)
            if best is None or score < best[0]:
                best = score, votes
        if best is None:
            break
        _, votes = best
        center = float(np.clip(np.median(votes), max(votes) - radius, min(votes) + radius))
        chosen.append(center)
        remaining = [[day for day in cuts if abs(day - center) > radius] for cuts in remaining]
    return np.array(sorted(chosen), dtype=float)


def pelt_labels(features, valid, config):
    return segment_pelt(features, valid, config.pelt_penalty, config.pelt_min_size, config.pelt_penalty_mode)


def anchor_cuts(features, dates, parcel, config, policy):
    """Fit one parcel's cuts from observed, unshifted reference dates."""
    if policy == 'full' or len(dates) <= config.seq_length:
        labels = pelt_labels(features[None], None, config)[0].cpu().numpy()
        return calendar_cuts(dates, labels)

    draws = CONSENSUS_DRAWS if policy == 'consensus' else 1
    indices = [sample_indices(len(dates), config.seq_length, config.seed, parcel, draw=i) for i in range(draws)]
    labels = pelt_labels(features[torch.as_tensor(indices, device=features.device)], None, config).cpu().numpy()
    votes = [calendar_cuts(dates[index], row) for index, row in zip(indices, labels)]
    return consensus_cuts(votes) if policy == 'consensus' else votes[0]


def encode_observations(encoder, inputs):
    pixels, mask, _, extra = inputs
    valid = mask.bool().any(-1)
    if not valid.any(-1).all():
        raise ValueError('Each sample requires an observed date')
    if valid.all():
        return encoder(pixels, mask, extra)
    observed_extra = None if extra is None else extra[:, None].expand(-1, valid.size(1), -1)[valid]
    observed = encoder(pixels[valid][:, None], mask[valid][:, None], observed_extra)
    features = observed.new_zeros((*valid.shape, observed.size(-1)))
    features[valid] = observed[:, 0]
    return features


class FollowupCalendar:
    def __init__(self, config):
        self.config = config
        self.policy = config.followup_cuts
        if self.policy not in CUT_POLICIES:
            raise ValueError(f'Unknown cut policy {self.policy!r}')
        self.segments = None
        self.cuts = {}

    def attach(self, teacher):
        self.reference = deepcopy(teacher.spatial_encoder).requires_grad_(False).eval()
        self.cuts.clear()

    def _anchors(self, inputs, parcels):
        features = encode_observations(self.reference, inputs).cpu()
        dates = inputs[2].cpu().numpy()
        valid = inputs[1].bool().any(-1).cpu()
        anchors = []
        for raw, day, mask, parcel in zip(features, dates, valid, parcels):
            observed = day[mask.numpy()]
            if parcel is None:
                parcel = ','.join(map(str, observed))
            anchors.append(anchor_cuts(raw[mask], observed, parcel, self.config, self.policy))
        return anchors

    @torch.no_grad()
    def prepare_target(self, weak, strong, parcels, keep):
        retained = _subset(strong, keep)
        if not len(retained[2]):
            self.segments = torch.empty_like(retained[2], dtype=torch.long)
            return
        if self.policy == 'view':
            self.segments = self.evaluate_segments(retained)
            return
        selected = keep.nonzero(as_tuple=True)[0].tolist()
        missing = [i for i in selected if parcels[i] not in self.cuts]
        if missing:
            keys = [parcels[i] for i in missing]
            self.cuts.update(zip(keys, self._anchors(_subset(weak, missing), keys)))
        self.segments = calendar_batch(retained[2], retained[1].bool().any(-1),
                                       [self.cuts[parcels[i]] for i in selected])

    @torch.no_grad()
    def evaluate_segments(self, inputs, parcels=None):
        valid = inputs[1].bool().any(-1)
        if self.policy == 'view':
            return pelt_labels(encode_observations(self.reference, inputs), valid, self.config)
        if parcels is None:
            parcels = [None] * len(valid)
        return calendar_batch(inputs[2], valid, self._anchors(inputs, parcels))


def _subset(inputs, index):
    return tuple(None if value is None else value[index] for value in inputs)
