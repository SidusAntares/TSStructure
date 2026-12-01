"""Bounded combination supervision for the source Selector."""
import torch
from torch.nn import functional as F

from models.segment_combinations import GUARDED_MIN_COVERAGE, candidate_masks, distinct_masks
from utils.segment_delete_stop import classify
from utils.segment_necessity import _margin


MARGIN_BUDGET = .25


class CombinationProbe:
    """Reuse frozen per-date LTAE scores and values across hard masks."""

    @torch.no_grad()
    def __init__(self, model, features, dates, valid):
        encoder = model.temporal_encoder
        if encoder.training or model.decoder.training:
            raise ValueError('Combination probing requires an evaluation-mode classifier')
        self.model = model
        encoded = encoder.encode_dates(features.detach(), dates, valid)
        _, _, _, self.values, self.scores = encoder.attention_heads(
            encoded, return_parts=True, return_scores=True, valid_time=valid, apply_dropout=False)

    @torch.no_grad()
    def embeddings(self, masks, enabled):
        rows, columns = enabled.nonzero(as_tuple=True)
        attention = self.scores[rows].masked_fill(~masks[rows, columns, None, :], -torch.inf).softmax(-1)
        pooled = (attention.unsqueeze(-2) @ self.values[rows]).flatten(1)
        return self.model.temporal_encoder.mlp(pooled)

    @torch.no_grad()
    def logits(self, masks, enabled):
        hidden = self.embeddings(masks, enabled)
        logits = self.model.decoder(hidden)
        result = logits.new_zeros((*enabled.shape, logits.size(-1)))
        result[enabled] = logits
        return result


@torch.no_grad()
def peer_candidate(descriptors, centers, valid, seeds, labels):
    """Transfer one complete verified mask from another same-class batch member."""
    batch = len(labels)
    donors = (labels[:, None] == labels[None, :]) & seeds.any(1)[None]
    donors.fill_diagonal_(False)
    donor = torch.rand(batch, batch, device=labels.device).masked_fill(~donors, -1.).argmax(1)
    donor_mask = seeds[donor]
    # Whole-mask transfer requires one-to-one chronological matches.
    unit = F.normalize(descriptors, dim=-1)
    shape_distance = 1. - unit[donor] @ unit.transpose(1, 2)
    date_distance = (centers[donor, :, None] - centers[:, None]).abs()
    possible = valid[:, None] & (date_distance <= 35) & (shape_distance <= .30)
    cost = (shape_distance + date_distance / 35).masked_fill(~possible, torch.inf)
    matches_cost, matches = cost.min(2)
    prefix = matches.masked_fill(~donor_mask, -1).cummax(1).values
    ordered = (matches[:, 1:] > prefix[:, :-1]) | ~donor_mask[:, 1:]
    usable = donors.any(1) & ordered.all(1) & (matches_cost.isfinite() | ~donor_mask).all(1)
    transfer = torch.zeros_like(valid, dtype=torch.long)
    transfer.scatter_add_(1, matches, (donor_mask & usable[:, None]).long())
    return transfer.bool()


def prefer_combinations(margins, coverage, enabled, full_margin):
    eligible = enabled & (full_margin[:, None] > 0)
    safe = eligible & (margins > 0) & (full_margin[:, None] - margins <= MARGIN_BUDGET)
    leans_first = margins[:, :, None] > margins[:, None, :] + 1e-6
    coverage_gap = coverage[:, None, :] - coverage[:, :, None]
    cheaper = (coverage_gap > 1e-6) | ((coverage_gap.abs() <= 1e-6) & leans_first)
    better = ((safe[:, :, None] & ~safe[:, None, :])
              | (safe[:, :, None] & safe[:, None, :] & cheaper)
              | (~safe[:, :, None] & ~safe[:, None, :] & leans_first))
    return safe, better & eligible[:, :, None] & eligible[:, None, :]


def proposal_loss(logits, masks, safe, better, valid):
    """Assign each verified alternative to a separate proposal head."""
    costs = torch.where(masks[:, None], F.softplus(-logits[:, :, None]), F.softplus(logits[:, :, None]))
    costs = (costs * valid[:, None, None]).sum(-1) / valid.sum(1)[:, None, None]
    batch, count = safe.shape
    rows = torch.arange(batch, device=safe.device)
    remaining_heads = torch.ones_like(safe)
    priority = better.sum(2).masked_fill(~safe, -1).argsort(dim=1, descending=True, stable=True)
    total = costs.new_zeros(())
    for option in priority.unbind(1):
        edge = costs[rows, :, option]
        head = edge.detach().masked_fill(~remaining_heads, torch.inf).argmin(1)
        admitted = safe[rows, option]
        remaining_heads = remaining_heads & ~(F.one_hot(head, count).bool() & admitted[:, None])
        total = total + (edge[rows, head] * admitted).sum()
    return total / safe.sum().clamp_min(1)


def _diagnostics(masks, enabled, coverage, fraction, chosen, safe, full_margin, transferred):
    rows = torch.arange(len(chosen), device=chosen.device)
    kept = masks[rows, chosen]
    intersection = ((masks[:, :, None] & masks[:, None, :]) * fraction[:, None, None]).sum(-1)
    union = coverage[:, :, None] + coverage[:, None, :] - intersection
    pairs = (enabled[:, :, None] & enabled[:, None, :]).tril(-1)
    pair_count = pairs.sum((1, 2))
    different = (coverage[:, :, None] - intersection > 1e-6) & (coverage[:, None, :] - intersection > 1e-6)
    oracle = coverage.masked_fill(~safe, torch.inf).amin(1)
    selected_coverage = coverage[rows, chosen]
    both_safe = safe[rows, chosen]
    regions = masks[..., 0].long() + (masks[..., 1:] & ~masks[..., :-1]).sum(2)
    separated = regions > 1
    return dict(unique_proposals=enabled.sum(1), multi_proposal=pair_count > 0,
                proposal_iou=(((intersection / union.clamp_min(1e-6)) * pairs).sum((1, 2))
                              / pair_count.clamp_min(1)),
                nonnested=(pairs & different).any(dim=(1, 2)),
                oracle_available=safe.any(1), oracle_coverage=oracle.masked_fill(~safe.any(1), 0.),
                full_correct=full_margin > 0, chosen_safe=both_safe,
                missed_safe=safe.any(1) & ~both_safe,
                safe_coverage_gap=(selected_coverage - oracle).masked_fill(~both_safe, 0.),
                selected_coverage=selected_coverage, all_selected=(kept == (fraction > 0)).all(1),
                max_proposal_coverage=coverage.masked_fill(~enabled, 0.).amax(1),
                has_separated_proposal=(separated & enabled).any(1),
                has_safe_separated_proposal=(separated & safe).any(1),
                chose_safe_separated=separated[rows, chosen] & both_safe,
                candidate_segments=(fraction > 0).sum(1), selected_segments=kept.sum(1),
                regions=regions[rows, chosen],
                peer_proposal=transferred & enabled[:, -1], peer_safe=transferred & safe[:, -1])


def summarize_diagnostics(data):
    def average(key, cohort=None):
        values = data[key] if cohort is None else data[key][data[cohort]]
        return values.float().mean().item() if values.numel() else None

    return dict(samples=len(data['regions']), full_correct=int(data['full_correct'].sum()),
                mean_unique_proposals=average('unique_proposals'),
                mean_proposal_observation_iou=average('proposal_iou', 'multi_proposal'),
                nonnested_rate=average('nonnested'),
                oracle_available_rate=average('oracle_available', 'full_correct'),
                mean_oracle_coverage=average('oracle_coverage', 'oracle_available'),
                mean_selected_coverage=average('selected_coverage'),
                mean_max_proposal_coverage=average('max_proposal_coverage'),
                separated_pool_rate=average('has_separated_proposal'),
                safe_separated_pool_rate=average('has_safe_separated_proposal', 'full_correct'),
                chose_safe_separated_rate=average('chose_safe_separated', 'has_safe_separated_proposal'),
                chosen_safe_rate=average('chosen_safe', 'full_correct'),
                missed_safe_rate=average('missed_safe', 'oracle_available'),
                mean_safe_coverage_gap=average('safe_coverage_gap', 'chosen_safe'),
                all_selected_rate=average('all_selected'), mean_regions=average('regions'),
                separated_rate=(data['regions'] > 1).float().mean().item(),
                mean_kept_segments=average('selected_segments'),
                mean_candidate_segments=average('candidate_segments'),
                peer_proposal_rate=average('peer_proposal'), peer_safe_rate=average('peer_safe', 'peer_proposal'))


def forward(model, selector, features, dates, segments, *, labels=None, full=False, ndvi=None, intervene=False,
            rank=False):
    tokens, membership, fraction, centers = selector.prepare(features, dates, segments)
    valid = segments >= 0
    valid_segments = fraction > 0
    logits = selector.propose(tokens).transpose(1, 2)
    with torch.no_grad():
        proposals = candidate_masks(logits, fraction, stochastic=selector.training, guarded=selector.guarded)
        transferred = torch.zeros(len(features), device=valid.device, dtype=torch.bool)
    full_logits = None
    if labels is not None:
        modes = [(layer, layer.training) for root in (model.temporal_encoder, model.decoder)
                 for layer in root.modules()]
        try:
            model.temporal_encoder.eval()
            model.decoder.eval()
            with torch.no_grad():
                probe = CombinationProbe(model, features, dates, valid)
                enabled = distinct_masks(proposals)
                point_masks = lambda masks: (masks.to(features.dtype) @ membership.to(features.dtype)) > 0
                is_full = (proposals == valid_segments[:, None]).all(2)
                if selector.training:
                    first_masks = torch.cat((valid[:, None], point_masks(proposals[:, :-1])), 1)
                    first_logits = probe.logits(first_masks, torch.cat((enabled[:, :1],
                                               enabled[:, :-1] & ~is_full[:, :-1]), 1))
                    full_logits, first_logits = first_logits[:, 0], first_logits[:, 1:]
                    first_logits = torch.where(is_full[:, :-1, None], full_logits[:, None], first_logits)
                    reference = _margin(full_logits, labels)
                    early = _margin(first_logits.flatten(0, 1),
                                    labels.repeat_interleave(first_logits.size(1))).view_as(enabled[:, :-1])
                    cover = (proposals[:, :-1] * fraction[:, None]).sum(2)
                    safe, better = prefer_combinations(early, cover, enabled[:, :-1], reference)
                    best = better.sum(2).argmax(1)
                    rows = torch.arange(len(best), device=best.device)
                    seeds = proposals[rows, best] & (safe.any(1) & ~is_full[rows, best])[:, None]
                    member = membership.to(features.dtype)
                    raw = features.detach()
                    point_indices = torch.arange(raw.size(1), device=valid.device)
                    first = point_indices.masked_fill(~membership, raw.size(1)).amin(2).clamp_max(raw.size(1)-1)
                    last = point_indices.masked_fill(~membership, -1).amax(2).clamp_min(0)
                    mean_feature = member @ raw / member.sum(2, keepdim=True).clamp_min(1)
                    trend = raw[rows[:, None], last] - raw[rows[:, None], first]
                    descriptors = torch.cat((F.normalize(mean_feature, dim=-1), .5 * F.normalize(trend, dim=-1)), -1)
                    peers = peer_candidate(descriptors, centers, valid_segments, seeds, labels)
                    duplicate = (peers[:, None] == proposals[:, :-1]).all(2).any(1)
                    transferred = peers.any(1) & ~duplicate
                    if selector.guarded:
                        transferred &= (peers * fraction).sum(1) >= GUARDED_MIN_COVERAGE - 1e-6
                    proposals[:, -1] = torch.where(transferred[:, None], peers, proposals[:, -1])
                    enabled = distinct_masks(proposals)
                    last_full = (proposals[:, -1:] == valid_segments[:, None]).all(2)
                    last_logits = probe.logits(point_masks(proposals[:, -1:]), enabled[:, -1:] & ~last_full)
                    last_logits = torch.where(last_full[..., None], full_logits[:, None], last_logits)
                    prediction = torch.cat((first_logits, last_logits), 1)
                else:
                    inputs = torch.cat((valid[:, None], point_masks(proposals)), 1)
                    results = probe.logits(inputs, torch.cat((enabled[:, :1], enabled & ~is_full), 1))
                    full_logits, prediction = results[:, 0], results[:, 1:]
                    prediction = torch.where(is_full[..., None], full_logits[:, None], prediction)
                    reference = _margin(full_logits, labels)
                margins = _margin(prediction.flatten(0, 1), labels.repeat_interleave(proposals.size(1))).view_as(enabled)
                coverage = (proposals * fraction[:, None]).sum(2)
                safe, better = prefer_combinations(margins, coverage, enabled, reference)
        finally:
            for layer, training in modes:
                layer.training = training
    else:
        enabled = distinct_masks(proposals)

    scores = selector.score_masks(tokens, fraction, proposals)
    chosen = scores.detach().masked_fill(~enabled, -torch.inf).argmax(1)
    rows = torch.arange(len(chosen), device=chosen.device)
    kept = proposals[rows, chosen]
    extra = dict(proposals=proposals, unique=enabled, scores=scores.detach(), chosen=chosen)
    if rank:
        extra['live_scores'] = scores
    if ndvi is not None:
        from utils.segment_event_uda import event_keep
        kept, extra['event'] = event_keep(kept, membership, dates, ndvi, intervene=intervene)
        if not intervene:
            del extra['event']['event_budget_feasible']
    if labels is not None:
        extra['diagnostic'] = _diagnostics(proposals, enabled, coverage, fraction, chosen, safe, reference, transferred)
        if selector.training:
            gap = scores[:, :, None] - scores[:, None, :]
            extra['ranking_loss'] = (F.softplus(-gap) * better).sum() / better.sum().clamp_min(1)
            extra['proposal_loss'] = proposal_loss(logits, proposals, safe, better, valid_segments)
            if getattr(selector, 'three_loss', False):
                from utils.followup_selector import compact_probabilities
                extra['compact_probabilities'] = compact_probabilities(logits, valid_segments)
            # Train the classifier on a verified compact teacher mask. Full is a fallback for
            # samples on which the bounded pool contains no verified candidate.
            teacher = better.sum(2).argmax(1)
            kept = torch.where(safe.any(1, keepdim=True), proposals[rows, teacher], valid_segments)
            extra['train_full_fallback'] = (~safe.any(1)).float().mean()
    if labels is not None and not selector.training and ndvi is None:
        keep_logits = prediction[rows, chosen]
    else:
        keep_logits = classify(model, features, dates, (membership & kept[..., None]).any(1))
        if full:
            full_logits = classify(model, features, dates, valid)
    return full_logits if full else None, keep_logits, dict(
        features=features, segments=segments, valid_time=valid, gate=kept[:, None],
        candidate_count=valid_segments.sum(1), selected_count=kept.sum(1),
        coverage=(fraction * kept).sum(1), fallback_rate=features.new_zeros(()), combination=extra)
