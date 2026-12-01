"""Source-only greedy deletion targets for the Selector."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from utils.segment_necessity import _margin


@torch.no_grad()
def greedy_targets(selected, labels, predict, min_margin=.25, margin_tol=.25, ce_tol=.01):
    initial = predict(torch.arange(len(labels), device=labels.device), selected)
    margin = _margin(initial, labels)
    ce = F.cross_entropy(initial, labels, reduction='none')
    active = (initial.argmax(1) == labels) & (margin >= min_margin)
    eligible = active.clone()
    kept = selected.clone()
    while True:
        rows, cuts = (kept & active[:, None] & (kept.sum(1, keepdim=True) > 1)).nonzero(as_tuple=True)
        if not rows.numel():
            break
        masks = kept[rows].clone()
        masks.scatter_(1, cuts[:, None], False)
        logits = torch.cat([predict(r, m) for r, m in zip(rows.split(128), masks.split(128))])
        trial_labels = labels[rows]
        trial_margin = _margin(logits, trial_labels)
        safe = ((logits.argmax(1) == trial_labels) & (margin[rows]-trial_margin <= margin_tol)
                & (F.cross_entropy(logits, trial_labels, reduction='none')-ce[rows] <= ce_tol))
        scores = trial_margin.new_full(kept.shape, -torch.inf)
        scores[rows, cuts] = trial_margin.masked_fill(~safe, -torch.inf)
        best, choice = scores.max(1)
        active = best.isfinite()
        accepted = active.nonzero(as_tuple=True)[0]
        kept[accepted, choice[accepted]] = False
    return selected & ~kept, eligible


def iterative_supervision(model, info, dates, labels):
    encoder, decoder = model.temporal_encoder, model.decoder
    modes = [(layer, layer.training) for root in (encoder, decoder) for layer in root.modules()]
    selected = info['gate'][:, 0].detach().bool()
    features = info['features'].detach()
    segments = info['segments']

    def predict(rows, gates):
        ids = segments[rows]
        valid = (ids >= 0) & gates.gather(1, ids.clamp_min(0))
        x = pad_sequence([a[m] for a, m in zip(features[rows], valid)], batch_first=True)
        t = pad_sequence([a[m] for a, m in zip(dates[rows], valid)], batch_first=True)
        mask = torch.arange(x.size(1), device=x.device)[None] < valid.sum(1, keepdim=True)
        return decoder(encoder(x, t, return_attention_scores=True, valid_time=mask)[0])

    try:
        encoder.eval()
        decoder.eval()
        dropped, eligible = greedy_targets(selected, labels, predict)
    finally:
        for layer, state in modes:
            layer.training = state
    # Softplus(z) is BCEWithLogits for the verified drop target (0).
    logits = info['keep_logits'][dropped]
    loss = F.softplus(logits).sum() / max(1, logits.numel())
    return loss, dict(delete_eligible=int(eligible.sum()), delete_verified=int(dropped.sum()))
