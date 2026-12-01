"""Equal-budget intervention on the strongest observed NDVI transition."""
import torch


def observed_ndvi(pixels, valid_pixels):
    """Archived Sentinel-2 band order uses B04 at index 2 and B08 at index 6."""
    red = (pixels[:, :, 2] * valid_pixels).sum(-1)
    nir = (pixels[:, :, 6] * valid_pixels).sum(-1)
    total = nir + red
    return ((nir - red) / total.clamp_min(1e-6)).masked_fill(total <= 1e-6, torch.nan)


def _exact_keep(base, required, lengths, max_points):
    """Complete required segments at the existing point budget, maximizing retained original points."""
    size = lengths.size(0)
    budget = (base * lengths).sum(1) - (required * lengths).sum(1)
    budget_index = budget.clamp_min(0)
    counts = torch.arange(max_points + 1, device=lengths.device)[None]
    scores = torch.full((size, max_points + 1), -max_points-1, device=lengths.device, dtype=torch.long)
    scores[:, 0] = 0
    decisions = []
    for j, length in enumerate(lengths.unbind(1)):
        previous = counts - length[:, None]
        prior = scores.gather(1, previous.clamp_min(0))
        option = prior + (base[:, j] * length)[:, None]
        can_add = (previous >= 0) & (prior >= 0) & (length > 0)[:, None] & ~required[:, j, None]
        take = can_add & (option > scores)
        scores = torch.where(take, option, scores)
        decisions.append(take)
    feasible = (budget >= 0) & (scores.gather(1, budget_index[:, None]).squeeze(1) >= 0)
    result = required.clone()
    remaining = budget_index
    for j in reversed(range(lengths.size(1))):
        take = decisions[j].gather(1, remaining[:, None]).squeeze(1)
        result[:, j] |= take
        remaining = remaining - take * lengths[:, j]
    return result, feasible


@torch.no_grad()
def event_keep(base, membership, dates, ndvi, *, intervene=True):
    """Keep two real observations on each side of a sustained change, with an exact budget."""
    support = torch.zeros(len(base), dtype=torch.bool, device=base.device)
    if dates.size(1) < 4:
        return base, dict(event_supported=support, event_budget_feasible=support,
                          event_changed=support, event_retained=support)
    windows = ndvi.unfold(1, 4, 1)
    date_windows = dates.unfold(1, 4, 1)
    gaps = date_windows.diff(dim=-1)
    valid = membership.any(1).unfold(1, 4, 1).all(2) & windows.isfinite().all(2)
    valid &= ((gaps > 0) & (gaps <= 30)).all(2) & (gaps.sum(2) <= 60)
    change = (windows[:, :, 2:].mean(2) - windows[:, :, :2].mean(2)).abs()
    valid &= change >= .10
    strongest = change.masked_fill(~valid, -torch.inf).argmax(1)
    support = valid.any(1)
    positions = torch.arange(dates.size(1), device=dates.device)[None]
    in_window = (positions >= strongest[:, None]) & (positions < strongest[:, None] + 4)
    required = (membership & in_window[:, None]).any(2) & support[:, None]
    already_kept = (required & ~base).sum(1) == 0
    feasible = support & already_kept
    kept = base
    if intervene and (support & ~already_kept).any():
        rows = (support & ~already_kept).nonzero(as_tuple=True)[0]
        proposal, can_fit = _exact_keep(base[rows], required[rows], membership[rows].sum(2), dates.size(1))
        feasible[rows] = can_fit
        kept = base.clone()
        kept[rows] = torch.where(can_fit[:, None], proposal, base[rows])
    return kept, dict(event_supported=support, event_budget_feasible=feasible,
                      event_retained=support & ~(required & ~kept).any(1),
                      event_changed=(kept != base).any(1))
