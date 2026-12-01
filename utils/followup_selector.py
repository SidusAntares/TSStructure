"""Selector supervision for the controlled three-domain follow-up."""
from collections import defaultdict

import torch
from torch.nn import functional as F

from utils.segment_combinations import CombinationProbe, prefer_combinations


THREE_LOSS_WEIGHTS = (.20, .40, .15)


def compact_probabilities(logits, valid):
    return logits[:, 1:].sigmoid().masked_fill(~valid[:, None], 0.)


def regularizer_values(probabilities):
    return probabilities.sum(-1).mean(), (1. - probabilities).prod(-1).mean()


def three_loss(info, dates, logits, labels):
    from utils.segment_consistency import source_consistency

    probabilities = info['combination']['compact_probabilities']
    count, empty = regularizer_values(probabilities)
    consistency, matches = source_consistency(
        dict(info, probabilities=probabilities.mean(1, keepdim=True)), dates, logits.detach(), labels)
    losses = count, empty, consistency
    return sum(weight * loss for weight, loss in zip(THREE_LOSS_WEIGHTS, losses)), {
        'followup_count': float(count.detach()), 'followup_empty': float(empty.detach()),
        'followup_consistency': float(consistency.detach()), 'followup_consistency_matches': matches,
    }


def view_rank_pairs(margins, coverage, valid):
    """Prefer masks with a consistent margin advantage at a similar date budget."""
    eligible = valid[:, :, None] & valid[:, None, :]
    for margin, fraction in zip(margins, coverage):
        gap = margin[:, :, None] - margin[:, None, :]
        difference = (fraction[:, :, None] - fraction[:, None, :]).abs()
        eligible = eligible & (margin[:, :, None] > 0) & (gap >= .10) & (difference <= .10 + 1e-6)
    return eligible


def point_masks(info, rows):
    segments = info['segments'][rows]
    proposals = info['combination']['proposals'][rows]
    indices = segments.clamp_min(0)[:, None].expand(-1, proposals.size(1), -1)
    return proposals.gather(2, indices) & (segments[:, None] >= 0)


def project_proposals(segments, dates, reference_dates, reference_valid, proposals):
    """Use the strong-view boundaries when probing a different sample of dates."""
    result = []
    for labels, day, other, valid, options in zip(segments, dates, reference_dates, reference_valid, proposals):
        good = labels >= 0
        labels, day = labels[good], day[good]
        first = torch.cat((labels.new_ones(1, dtype=torch.bool), labels[1:] != labels[:-1]))
        groups, starts = labels[first], day[first]
        cuts = torch.searchsorted(starts[1:].contiguous(), other.contiguous(), right=True)
        result.append(options[:, groups[cuts]] & valid[None])
    return torch.stack(result)


@torch.no_grad()
def probe_margins(model, features, dates, valid, masks, enabled, labels):
    masks = torch.cat((valid[:, None], masks), 1)
    enabled = torch.cat((valid.any(1, keepdim=True), enabled), 1)
    logits = CombinationProbe(model, features, dates, valid).logits(masks, enabled)
    true_class = labels[:, None, None].expand(-1, logits.size(1), 1)
    margins = logits.gather(-1, true_class).squeeze(-1) - logits.scatter(-1, true_class, -torch.inf).amax(-1)
    return margins[:, 0], margins[:, 1:]


def ranking_loss(scores, pairs):
    loss = F.softplus(scores[:, None, :] - scores[:, :, None])
    count = pairs.sum((1, 2))
    per_parcel = (loss * pairs).sum((1, 2)) / count.clamp_min(1)
    return per_parcel.sum() / (count > 0).sum().clamp_min(1)


class TargetViewRanking:
    def __init__(self, config):
        self.config = config
        self.epoch = 0
        self.counts = defaultdict(lambda: [0, 0, 0])

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.counts.clear()

    def loss(self, teacher, source_info, target_info, source, weak, strong, high,
             source_labels, target_labels, diagnostic_labels, shift, step):
        if self.epoch < 3 or step % 4:
            return source_info['features'].new_zeros(())

        dates = source[2]
        rows = torch.arange(len(dates), device=dates.device).roll(-step)[:8]
        combo = source_info['combination']
        masks = point_masks(source_info, rows)
        valid = source_info['valid_time'][rows]
        full_margin, margins = probe_margins(teacher, source_info['features'][rows], dates[rows], valid,
                                             masks, combo['unique'][rows], source_labels[rows])
        coverage = masks.sum(-1) / valid.sum(1, keepdim=True)
        safe, pairs = prefer_combinations(margins, coverage, combo['unique'][rows], full_margin)
        source_loss = ranking_loss(combo['live_scores'][rows], pairs & safe[:, :, None])
        if target_info is None:
            return .10 * source_loss

        selected_rows = high.nonzero(as_tuple=True)[0]
        rows = torch.arange(len(selected_rows), device=high.device).roll(-step)[:8]
        batch_rows = selected_rows[rows]
        weak = tuple(x[batch_rows] if x is not None else None for x in weak)
        strong = tuple(x[batch_rows] if x is not None else None for x in strong)
        labels = target_labels[batch_rows]
        combo = target_info['combination']
        with torch.no_grad():
            strong_valid = target_info['valid_time'][rows]
            weak_valid = weak[1].bool().any(-1)
            # A separate generator leaves the training data and model RNG unchanged.
            generator = torch.Generator(device=high.device)
            generator.manual_seed(self.config.seed + self.epoch * self.config.steps_per_epoch + step)
            noise = torch.rand(weak_valid.shape, generator=generator, device=high.device)
            ids = noise.masked_fill(~weak_valid, -1.).topk(min(30, weak_valid.size(1)), dim=1).indices
            sparse_valid = torch.zeros_like(weak_valid).scatter_(1, ids, True) & weak_valid
            observed = point_masks(target_info, rows)
            other = project_proposals(target_info['segments'][rows], strong[2], weak[2], sparse_valid,
                                      combo['proposals'][rows])
            enabled = combo['unique'][rows] & (observed.sum(-1) >= 3) & (other.sum(-1) >= 3)
            views = ((strong, strong_valid, observed), (weak, sparse_valid, other))
            scored = []
            fractions = []
            for inputs, valid, masks in views:
                features = teacher.spatial_encoder(inputs[0], inputs[1], inputs[3])
                features = teacher.adapt_features(features, inputs[2], valid, domain='target')
                scored.append(probe_margins(teacher, features, inputs[2] + shift, valid, masks, enabled, labels))
                fractions.append(masks.sum(-1) / valid.sum(1, keepdim=True))
            (full_first, first), (full_other, second) = scored
            enabled = enabled & (full_first[:, None] > 0) & (full_other[:, None] > 0)
            target_pairs = view_rank_pairs((first, second), fractions, enabled)
            for truth, label, admitted in zip(diagnostic_labels[batch_rows.cpu()].tolist(), labels.tolist(),
                                               target_pairs.any(dim=(1, 2)).tolist()):
                stat = self.counts[self.config.classes[truth]]
                stat[0] += 1
                stat[1] += admitted
                stat[2] += admitted and truth == label
        return .10 * (source_loss + ranking_loss(combo['live_scores'][rows], target_pairs))
