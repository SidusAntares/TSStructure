"""Contextual proposals of complete PELT segment masks."""
import torch
from torch import nn

from models.segment_selector import DETACHED_DROP_PROTOCOL, SegmentSelector


PROPOSALS = 4
GUARDED_MIN_COVERAGE = .40


def _pack(priority, fraction, budget, available, required=None, *, reach_budget=False):
    if required is None:
        required = torch.zeros_like(available)
    budget = budget - (fraction * required).sum(1)
    available = available & ~required
    order = priority.masked_fill(~available, -torch.inf).argsort(dim=1, descending=True, stable=True)
    lengths = (fraction * available).gather(1, order)
    cumulative = lengths.cumsum(1)
    if reach_budget:
        fits = cumulative - lengths < budget[:, None] - 1e-6
    else:
        fits = cumulative <= budget[:, None] + 1e-6
    selected = fits & available.gather(1, order)
    selected[:, 0] |= ~(selected.any(1) | required.any(1)) & available.any(1)
    return torch.zeros_like(available).scatter(1, order, selected) | required


def _guarded_masks(priorities, fraction, budgets):
    """Keep a broad anchor, a contiguous block and an explicitly separated option."""
    valid = fraction > 0
    positions = torch.arange(fraction.size(1), device=fraction.device)
    main = _pack(priorities[:, 0], fraction, budgets[:, 0].clamp(.75, .85), valid, reach_budget=True)
    independent = _pack(priorities[:, 3], fraction, budgets[:, 3].clamp(GUARDED_MIN_COVERAGE, .68),
                        valid, reach_budget=True)

    # Contiguous intervals can be scored with prefix sums of lengths and proposal logits.
    coverage_prefix = fraction.cumsum(1)
    coverage_before = coverage_prefix - fraction
    coverage = coverage_prefix[:, None, :] - coverage_before[:, :, None]
    compact_scores = priorities[:, 1] * fraction
    cumulative = compact_scores.cumsum(1)
    interval_score = cumulative[:, None, :] - (cumulative - compact_scores)[:, :, None]
    target = budgets[:, 1].clamp(GUARDED_MIN_COVERAGE, .55)
    interval_score = interval_score / coverage.clamp_min(1e-6) - .3 * (coverage - target[:, None, None]).abs()
    ordered = positions[:, None] <= positions[None, :]
    eligible = (ordered & valid[:, :, None] & valid[:, None, :]
                & (coverage >= GUARDED_MIN_COVERAGE - 1e-6))
    in_band = eligible & (coverage <= .62)
    # A long segment may make the preferred band unattainable.
    compact_score = torch.where(in_band.any(dim=(1, 2))[:, None, None],
                                interval_score.masked_fill(~in_band, -torch.inf),
                                -coverage.masked_fill(~eligible, torch.inf))
    chosen = compact_score.flatten(1).argmax(1)
    left, right = chosen // len(positions), chosen % len(positions)
    compact = (positions >= left[:, None]) & (positions <= right[:, None]) & valid

    # Two nonadjacent anchors keep at least one complete intervening segment out.
    used = (compact * fraction).sum(1)
    budget = (used + .10).clamp(max=.75)
    anchor_size = fraction[:, :, None] + fraction[:, None, :]
    anchor_ok = ((positions[None, :] - positions[:, None] >= 2)
                 & valid[:, :, None] & valid[:, None, :] & (anchor_size <= budget[:, None, None] + 1e-6))
    priority = priorities[:, 2]
    anchor_score = priority[:, :, None] + priority[:, None, :]
    picked = anchor_score.masked_fill(~anchor_ok, -torch.inf).flatten(1).argmax(1)
    left, right = picked // len(positions), picked % len(positions)
    inside = (positions > left[:, None]) & (positions < right[:, None]) & valid
    bridge = priority.masked_fill(~inside, torch.inf).argmin(1, keepdim=True)
    anchors = (positions == left[:, None]) | (positions == right[:, None])
    available = valid.scatter(1, bridge, False)
    separated = _pack(priority, fraction, budget, available, anchors)
    left_to_fill = budget - (separated * fraction).sum(1)
    smaller = available & (fraction <= left_to_fill[:, None] + 1e-6)
    separated = _pack(priority, fraction, budget, smaller, separated)
    usable = anchor_ok.any(dim=(1, 2)) & ((separated * fraction).sum(1) >= GUARDED_MIN_COVERAGE - 1e-6)
    separated = torch.where(usable[:, None], separated, compact)
    return torch.stack((main, compact, separated, independent), dim=1)


def candidate_masks(logits, fraction, stochastic=False, *, guarded=False):
    """Propose a main mask, a compact mask, a replacement, and an independent mask."""
    valid = fraction > 0
    budgets = (logits.sigmoid() * fraction[:, None]).sum(2)
    priorities = logits
    if stochastic:
        # A bounded perturbation exposes alternatives while preserving the learned budgets.
        priorities = logits + .8 * (2 * torch.rand_like(logits) - 1)
    if guarded:
        return _guarded_masks(priorities, fraction, budgets)
    main = _pack(priorities[:, 0], fraction, budgets[:, 0], valid)
    used = (main * fraction).sum(1)
    compact = _pack(priorities[:, 1], fraction, torch.minimum(budgets[:, 1], .65 * used), valid)

    # Build the alternative in one pass, forcing a different piece at comparable cost.
    outside = valid & ~main & (fraction <= used[:, None] + 1e-6)
    enter = priorities[:, 2].masked_fill(~outside, -torch.inf).argmax(1, keepdim=True)
    leave = priorities[:, 2].masked_fill(~main, torch.inf).argmin(1, keepdim=True)
    required = torch.zeros_like(valid).scatter(1, enter, True) & outside
    available = valid.scatter(1, leave, False)
    alternative = _pack(priorities[:, 2], fraction, used, available, required)
    comparable = (alternative * fraction).sum(1) >= used - .10 - 1e-6
    alternative = torch.where((outside.any(1) & comparable)[:, None], alternative, main)
    independent = _pack(priorities[:, 3], fraction, budgets[:, 3], valid)
    return torch.stack((main, compact, alternative, independent), dim=1)


def distinct_masks(masks):
    identical = (masks[:, :, None] == masks[:, None, :]).all(-1)
    return ~identical.tril(-1).any(-1)


class CombinationSelector(SegmentSelector):
    is_combination = True

    def __init__(self, width, heads, dropout, *, guarded=False, three_loss=False):
        super().__init__(width=width, heads=heads, dropout=dropout, protocol=DETACHED_DROP_PROTOCOL)
        del self.scorer
        self.guarded = guarded
        self.three_loss = three_loss
        self.token = nn.Linear(width + 3, width)
        self.context = nn.MultiheadAttention(width, 1, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(width)
        self.propose = nn.Linear(width, PROPOSALS)
        self.rank = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1))
        with torch.no_grad():
            self.propose.bias.copy_(torch.tensor([.9, -.2, .5, 0.]))

    def prepare(self, features, dates, segments):
        features = features.detach()
        content, member, lengths, valid, _ = self.encode_segments(features, segments)
        original = dates[:, None]
        start = original.masked_fill(~member, torch.iinfo(dates.dtype).max).amin(-1).masked_fill(~valid, 0)
        end = original.masked_fill(~member, torch.iinfo(dates.dtype).min).amax(-1).masked_fill(~valid, 0)
        fraction = lengths / lengths.sum(1, keepdim=True)
        tokens = self.token(torch.cat((content, start[..., None]/365., end[..., None]/365.,
                                       fraction[..., None]), dim=-1))
        interaction = self.context(tokens, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0]
        return self.norm(tokens + interaction), member, fraction, (start + end) * .5

    def mask_descriptors(self, tokens, fraction, masks):
        total = masks.sum(2)
        average = (masks.to(tokens.dtype) @ tokens) / total[..., None]
        strongest = tokens[:, None].masked_fill(~masks[..., None], -torch.inf).amax(2)
        coverage = (masks * fraction[:, None]).sum(2)
        count_fraction = total / (fraction > 0).sum(1, keepdim=True)
        return torch.cat((average, strongest, coverage[..., None], count_fraction[..., None]), dim=-1)

    def score_masks(self, tokens, fraction, masks):
        return self.rank(self.mask_descriptors(tokens, fraction, masks)).squeeze(-1)
