"""Rank existing whole-combination proposals by portable class evidence."""

import torch
from torch.nn import functional as F

from models.segment_combinations import candidate_masks, distinct_masks
from utils.segment_combinations import MARGIN_BUDGET, CombinationProbe
from utils.source_segment_refinement import calendar_batch
from utils.whole_shapelet_uda import class_scores, project_keep


SOURCE_EPOCHS = 5
BUDGET_SLACK = .10
RANK_WEIGHT = .10
RANK_INTERVAL = 4


def candidate_pairs(gap, distance, coverage, safe, preferred):
    """Prefer better same-class separation among comparably sized safe masks."""
    return (preferred[:, :, None] & safe[:, :, None] & safe[:, None, :]
            & ((coverage[:, :, None]-coverage[:, None, :]).abs() <= BUDGET_SLACK)
            & (gap[:, :, None] > gap[:, None, :] + .02)
            & (distance[:, :, None] <= distance[:, None, :] + .01))


def rank_loss(scores, pairs, balance=None):
    difference = scores[:, :, None] - scores[:, None, :]
    n = pairs.sum((1, 2))
    per_parcel = (F.softplus(-difference)*pairs).sum((1, 2)) / n.clamp_min(1)
    weight = (n > 0).to(scores) if balance is None else (n > 0)*balance
    return (per_parcel * weight).sum() / weight.sum().clamp_min(1.e-8)


def candidate_counts(viable, chosen):
    available = viable.any(1)
    selected = viable.gather(1, chosen[:, None]).squeeze(1)
    return dict(candidate_available=available, top1_available=selected, ranking_miss=available & ~selected)


def logit_margins(logits, labels):
    index = labels.view(-1, 1, 1).expand(*logits.shape[:2], 1)
    return logits.gather(2, index).squeeze(2) - logits.scatter(2, index, -torch.inf).amax(2)


def class_geometry(embeddings, labels, bank, query_parcels, bank_parcels):
    repeated = query_parcels.repeat_interleave(embeddings.size(1)-1) if query_parcels is not None else None
    distances = class_scores(embeddings[:, 1:].flatten(0, 1), bank, repeated, bank_parcels)
    distances = distances.view(*embeddings[:, 1:].shape[:2], -1)
    index = labels.view(-1, 1, 1).expand(*distances.shape[:2], 1)
    same = distances.gather(2, index).squeeze(2)
    rival = distances.scatter(2, index, torch.inf).amin(2)
    return same, rival-same


@torch.no_grad()
def candidate_evidence(runtime, selector, full, short, labels, *, shift=0,
                       parcels=None, raw=None, segments=None):
    """Score identical candidate observation sets on full and sampled views."""
    model = runtime.reference
    raw = runtime.spatial(full) if raw is None else raw
    valid, short_valid = full[1].bool().any(-1), short[1].bool().any(-1)
    if segments is None:
        segments = calendar_batch(full[2], valid, runtime.anchors(full, raw))
    tokens, members, fraction, _ = selector.prepare(raw, full[2], segments)
    proposals = candidate_masks(selector.propose(tokens).transpose(1, 2), fraction, stochastic=False,
                                guarded=selector.guarded)
    unique = distinct_masks(proposals)
    get_masks = (proposals.to(raw) @ members.to(raw)) > 0
    masks = torch.cat((valid[:, None], get_masks), dim=1)
    count = masks.size(1)
    short_mask = project_keep(full[2].repeat_interleave(count, 0), masks.flatten(0, 1),
        short[2].repeat_interleave(count, 0), short_valid.repeat_interleave(count, 0)).view(len(raw), count, -1)
    supported = (short_mask[:, 1:].sum(2) >= 3) & unique
    short_mask[:, 0] = short_valid
    enabled = torch.cat((torch.ones_like(unique[:, :1]), unique), 1)
    short_enabled = torch.cat((enabled[:, :1], supported), 1)

    def probe(raw, dates, valid, keep, options):
        head = CombinationProbe(model, raw, dates + shift, valid)
        vectors = head.embeddings(keep, options)
        embeddings = vectors.new_zeros((len(raw), count, vectors.size(-1)))
        embeddings[options] = vectors
        logits = model.decoder(embeddings.flatten(0, 1)).view(len(raw), count, -1)
        margins = logit_margins(logits, labels)
        safe = ((margins[:, 1:] > 0) & (margins[:, :1] > 0)
                & (margins[:, :1]-margins[:, 1:] <= MARGIN_BUDGET))
        distance, gap = class_geometry(embeddings, labels, runtime.bank, parcels, runtime.bank_parcels)
        return safe, distance, gap

    f_safe, f_same, f_gap = probe(raw, full[2], valid, masks, enabled)
    s_safe, s_same, s_gap = probe(runtime.spatial(short), short[2], short_valid, short_mask, short_enabled)
    distance, gap = torch.maximum(f_same, s_same), torch.minimum(f_gap, s_gap)
    valid_geometry = distance.isfinite() & gap.isfinite() & supported
    safe = f_safe & s_safe & valid_geometry
    correct = valid_geometry & (gap > 0)
    qualifies = (correct & (distance <= runtime.radius[labels, None]) & (gap >= runtime.margin[labels, None]))
    descriptors = selector.mask_descriptors(tokens, fraction, proposals)
    return dict(descriptors=descriptors, coverage=(proposals * fraction[:, None]).sum(2),
                distance=distance, gap=gap, unique=unique, valid_geometry=valid_geometry,
                safe=safe, correct=correct, qualifies=qualifies)


def select_with_rank(selector, evidence):
    scores = selector.rank(evidence['descriptors']).squeeze(-1)
    chosen = scores.masked_fill(~evidence['unique'], -torch.inf).argmax(1)
    return scores, chosen


class RankingReplay:
    def __init__(self, batches, device, seed):
        pairs = torch.cat([b['pairs'] for b in batches])
        active = pairs.any((1, 2))
        self.pairs = pairs[active].to(device)
        self.descriptors = torch.cat([b['descriptors'] for b in batches])[active].to(device)
        labels = torch.cat([b['labels'] for b in batches])[active]
        self.weights = labels.bincount()[labels].float().reciprocal()
        self.generator = torch.Generator().manual_seed(seed)

    def sample(self, selector, batch_size=128):
        if not len(self.pairs):
            return self.descriptors.new_zeros(())
        ids = torch.multinomial(self.weights, batch_size, replacement=True, generator=self.generator)
        ids = ids.to(self.descriptors.device)
        scores = selector.rank(self.descriptors[ids]).squeeze(-1)
        return rank_loss(scores, self.pairs[ids])


def target_rank_loss(runtime, weak, strong, labels, high, step):
    if not runtime.active or step % RANK_INTERVAL:
        return None
    source_loss = runtime.replay.sample(runtime.selector)
    if bool(high.any()):
        inputs = tuple(x[high] if x is not None else None for x in weak)
        sampled = tuple(x[high] if x is not None else None for x in strong)
        rows = high.nonzero(as_tuple=True)[0].tolist()
        cuts = [runtime.weak_cuts[i] for i in rows]
        segments = calendar_batch(inputs[2], inputs[1].bool().any(-1), cuts)
        evidence = candidate_evidence(runtime, runtime.selector, inputs, sampled, labels[high],
                                     shift=runtime.shift, raw=runtime.weak_raw[high], segments=segments)
        scores, _ = select_with_rank(runtime.selector, evidence)
        pairs = candidate_pairs(evidence['gap'], evidence['distance'], evidence['coverage'],
                                evidence['safe'], evidence['qualifies'])
        target_loss = rank_loss(scores, pairs)
        return source_loss, target_loss, high.nonzero(as_tuple=True)[0], pairs
    empty = torch.empty(0, dtype=torch.long, device=high.device)
    return source_loss, source_loss.new_zeros(()), empty, high.new_empty((0, 0, 0))
