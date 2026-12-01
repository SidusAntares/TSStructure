"""Guarded source training rollouts and independent delete/stop inference."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from utils.segment_necessity import _margin

MARGIN_BUDGET = .25
COVERAGE_PREFERENCE = .05


def proposal_ratio(epoch):
    return 0. if epoch <= 5 else .25 if epoch <= 9 else .5 if epoch <= 13 else .75 if epoch <= 17 else 1.


def classify(model, features, dates, masks):
    x = pad_sequence([a[m] for a, m in zip(features, masks)], batch_first=True)
    t = pad_sequence([a[m] for a, m in zip(dates, masks)], batch_first=True)
    valid = torch.arange(x.size(1), device=x.device)[None] < masks.sum(1, keepdim=True)
    encoded = model.temporal_encoder(x, t, return_attention_scores=True, valid_time=valid)[0]
    return model.decoder(encoded)


def points(membership, kept):
    return (membership & kept[..., None]).any(1)


@torch.no_grad()
def probe(predict, rows, kept, labels, reference):
    local, cuts = kept.nonzero(as_tuple=True)
    trials = kept[local].clone()
    trials.scatter_(1, cuts[:, None], False)
    indices = rows[local]
    logits = torch.cat([predict(r, m) for r, m in zip(indices.split(128), trials.split(128))])
    margins = _margin(logits, labels[indices])
    safe = (margins > 0) & (reference[indices] - margins <= MARGIN_BUDGET)
    options = torch.zeros_like(kept)
    options[local, cuts] = safe
    values = margins.new_full(kept.shape, -1e4)
    values[local, cuts] = (margins - reference[indices]) / MARGIN_BUDGET
    return options, values


def rollout(selector, tokens, fraction, valid, labels, predict, learner):
    kept = valid.clone()
    reference = _margin(predict(torch.arange(len(labels), device=labels.device), kept), labels)
    eligible = reference > 0
    active = eligible & (kept.sum(1) > 1)
    stop_losses, delete_losses, safety_losses = [], [], []
    use_safety = getattr(selector, 'safety', None) is not None
    early = bad = proposals = vetoes = 0
    while active.any():
        rows = active.nonzero(as_tuple=True)[0]
        current = kept[rows]
        safe, values = probe(predict, rows, current, labels, reference)
        if use_safety:
            stop, deletion, safety = selector.decision_scores(tokens[rows], fraction[rows], current)
            step_losses = F.binary_cross_entropy_with_logits(safety, safe.to(safety.dtype), reduction='none')
            positive, negative = safe, current & ~safe
            pos_n, neg_n = positive.sum(1), negative.sum(1)
            # Give each label group equal weight when both occur in a state.
            safety_losses.append(((step_losses*positive).sum(1)/pos_n.clamp_min(1)
                                  + (step_losses*negative).sum(1)/neg_n.clamp_min(1))
                                 / ((pos_n > 0).long() + (neg_n > 0).long()))
            proceeds, proposed, allowed = selector.actions(stop.detach(), deletion.detach(), safety.detach(), current)
        else:
            stop, deletion = selector.policy(tokens[rows], fraction[rows], current)
            proceeds, proposed = stop.detach() < 0, deletion.detach().argmax(1)
        more = safe.any(1)
        stop_losses.append(F.binary_cross_entropy_with_logits(stop, (~more).float(), reduction='none'))
        active[rows] = False
        on_policy = learner[rows]
        proposals += int(on_policy.sum())
        early += int((on_policy & more & ~proceeds).sum())
        if use_safety:
            vetoes += int((on_policy & (stop.detach() < 0) & ~allowed.any(1)).sum())
        if more.any():
            ranking = (values[more] + COVERAGE_PREFERENCE*fraction[rows[more]]).masked_fill(~safe[more], -torch.inf)
            target = ranking.softmax(1)
            delete_losses.append(-(target * deletion[more].log_softmax(1)).sum(1))
            greedy = ranking.argmax(1)
            choice = proposed[more]
            safe_choice = safe[more].gather(1, choice[:, None]).squeeze(1)
            follows = on_policy[more] & proceeds[more]
            bad += int((follows & ~safe_choice).sum())
            next_rows = rows[more]
            kept[next_rows, torch.where(follows & safe_choice, choice, greedy)] = False
            active[next_rows] = kept[next_rows].sum(1) > 1
        bad += int((on_policy & ~more & proceeds).sum())
    zero = tokens.sum()*0.
    stop_loss = torch.cat(stop_losses).mean() if stop_losses else zero
    delete_loss = torch.cat(delete_losses).mean() if delete_losses else zero
    metrics = dict(eligible=int(eligible.sum()), proposals=proposals, rejected_deletions=bad, early_stops=early)
    if use_safety:
        metrics.update(safety_loss=torch.cat(safety_losses).mean() if safety_losses else zero,
                       safety_vetoes=vetoes)
    return kept, stop_loss, delete_loss, metrics


def forward(model, selector, features, dates, segments, *, labels=None, ratio=0., full=False, diagnose=False):
    tokens, membership, fraction, valid = selector.prepare(features, dates, segments)

    @torch.no_grad()
    def predict(rows, gates):
        return classify(model, features.detach()[rows], dates[rows], points(membership[rows], gates))

    metrics = {}
    if labels is not None and not diagnose:
        layers = [(m, m.training) for root in (model.temporal_encoder, model.decoder) for m in root.modules()]
        try:
            model.temporal_encoder.eval()
            model.decoder.eval()
            learner = torch.rand(len(labels), device=labels.device) < ratio
            kept, stop_loss, delete_loss, metrics = rollout(selector, tokens, fraction, valid, labels, predict, learner)
            metrics['stop_loss'], metrics['delete_loss'] = stop_loss, delete_loss
        finally:
            for layer, training in layers:
                layer.training = training
    else:
        on_state = None
        if diagnose and getattr(selector, 'safety', None) is not None:
            ref = _margin(predict(torch.arange(len(labels), device=labels.device), valid), labels)
            metrics.update(accepted_feasible=0, raw_top1_unsafe=0, gated_top1_unsafe=0,
                           veto_feasible=0, accepted_without_safe=0)

            def on_state(rows, current, stop, scores, again, chosen, allowed):
                check = (ref[rows] > 0) & (stop < 0)
                if not check.any():
                    return
                actual, _ = probe(predict, rows[check], current[check], labels, ref)
                feasible = actual.any(1)
                accepted = again[check]
                comparable = feasible & accepted
                raw = scores[check].argmax(1)
                raw_ok = actual.gather(1, raw[:, None]).squeeze(1)
                chosen_ok = actual.gather(1, chosen[check, None]).squeeze(1)
                metrics['accepted_feasible'] += int(comparable.sum())
                metrics['raw_top1_unsafe'] += int((comparable & ~raw_ok).sum())
                metrics['gated_top1_unsafe'] += int((comparable & ~chosen_ok).sum())
                metrics['veto_feasible'] += int((feasible & ~accepted).sum())
                metrics['accepted_without_safe'] += int((~feasible & accepted).sum())

        kept = selector.select(tokens, fraction, valid, on_state=on_state)
    # Prediction is computed before the optional, read-only evaluation probe.
    keep_logits = classify(model, features, dates, points(membership, kept))
    full_logits = classify(model, features, dates, segments >= 0) if full else None
    if diagnose:
        reference = _margin(full_logits, labels)
        margin = _margin(keep_logits, labels)
        eligible = reference > 0
        unsafe = eligible & ((margin <= 0) | (reference-margin > MARGIN_BUDGET))
        check = eligible & ~unsafe & (kept.sum(1) > 1)
        rows = check.nonzero(as_tuple=True)[0]
        early = int(probe(predict, rows, kept[rows], labels, reference)[0].any(1).sum()) if len(rows) else 0
        metrics.update(eligible=int(eligible.sum()), unsafe=int(unsafe.sum()), early=early)
    starts = kept[:, 0].long() + (kept[:, 1:] & ~kept[:, :-1]).sum(1)
    return full_logits, keep_logits, dict(features=features, segments=segments, valid_time=segments >= 0,
        gate=kept[:, None], candidate_count=valid.sum(1), selected_count=kept.sum(1),
        coverage=(fraction*kept).sum(1), regions=starts, all_selected=(kept == valid).all(1),
        fallback_rate=features.new_zeros(()), delete_stop=metrics)
