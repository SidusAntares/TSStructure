"""Contextual delete/stop policy built on the existing INSHAPE segment encoder."""
import torch
from torch import nn

from models.segment_selector import SegmentSelector, DETACHED_DROP_PROTOCOL


class DeleteStopSelector(SegmentSelector):
    is_delete_stop = True

    def __init__(self, width, heads, dropout, *, safety=False, safety_threshold=.50):
        super().__init__(width=width, heads=heads, dropout=dropout, protocol=DETACHED_DROP_PROTOCOL)
        del self.scorer
        self.token = nn.Sequential(nn.Linear(width + 3, width), nn.GELU())
        self.stop = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1))
        self.delete = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.safety_threshold = safety_threshold
        self.safety = (nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))
                       if safety else None)

    def prepare(self, features, dates, segments):
        content, memberships, lengths, valid, _ = self.encode_segments(features.detach(), segments)
        date = dates[:, None, :]
        start = date.masked_fill(~memberships, torch.iinfo(dates.dtype).max).amin(-1).masked_fill(~valid, 0)
        end = date.masked_fill(~memberships, torch.iinfo(dates.dtype).min).amax(-1).masked_fill(~valid, 0)
        fraction = lengths / lengths.sum(1, keepdim=True)
        tokens = self.token(torch.cat((content, start[..., None]/365., end[..., None]/365.,
                                       fraction[..., None]), dim=-1))
        return tokens, memberships, fraction, valid

    def decision_scores(self, tokens, fraction, kept):
        n = kept.sum(1, keepdim=True)
        total = (tokens * kept[..., None]).sum(1)
        obs = (fraction * kept).sum(1, keepdim=True)
        valid = fraction > 0
        base = (tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        summary = torch.cat((total/n, base, obs, n/valid.sum(1, keepdim=True)), dim=-1)
        rest = (total[:, None] - tokens) / (n-1).clamp_min(1)[..., None]
        candidates = torch.cat((tokens, rest, base[:, None].expand_as(tokens)), dim=-1)
        choice = self.delete(candidates).squeeze(-1)
        safety = self.safety(candidates).squeeze(-1) if self.safety is not None else None
        return self.stop(summary).squeeze(-1), choice.masked_fill(~kept, -1e4), safety

    def policy(self, tokens, fraction, kept):
        return self.decision_scores(tokens, fraction, kept)[:2]

    def actions(self, stop, deletion, safety, kept, threshold=None):
        threshold = self.safety_threshold if threshold is None else threshold
        allowed = kept if safety is None else kept & (safety.sigmoid() >= threshold)
        if safety is not None and threshold == 1.:
            allowed = torch.zeros_like(kept)  # explicit all-kept calibration endpoint
        chosen = deletion.masked_fill(~allowed, -torch.inf).argmax(1)
        return (stop < 0) & allowed.any(1), chosen, allowed

    @torch.no_grad()
    def select(self, tokens, fraction, valid, *, threshold=None, on_state=None):
        kept = valid.clone()
        active = kept.sum(1) > 1
        while active.any():
            rows = active.nonzero(as_tuple=True)[0]
            current = kept[rows]
            stop, deletion, safety = self.decision_scores(tokens[rows], fraction[rows], current)
            active[rows] = False
            again, choice, allowed = self.actions(stop, deletion, safety, current, threshold)
            if on_state is not None:
                on_state(rows, current, stop, deletion, again, choice, allowed)
            continuing = rows[again]
            kept[continuing, choice[again]] = False
            active[continuing] = kept[continuing].sum(1) > 1
        return kept
