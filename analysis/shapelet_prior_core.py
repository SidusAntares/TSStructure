"""Calendar, support and matched-window operations for the frozen Shapelet audit."""

from itertools import product

import numpy as np


def opportunity(dates, bounds, minimum=3):
    """Each component needs its own observed dates, in chronological order."""
    dates = np.unique(dates)
    last = -np.inf
    for left, right in bounds:
        eligible = dates[(dates > last) & (dates >= left) & (dates <= right)]
        if len(eligible) < minimum:
            return False
        last = eligible[minimum - 1]
    return True


def support_record(panel, supporters, bounds):
    eligible = {parcel for parcel, dates in panel.items() if opportunity(dates, bounds)}
    support = set(supporters)
    overlap = len(eligible & support)
    return dict(parcels=len(panel), support=len(support), support_rate=len(support) / len(panel),
                eligible=len(eligible), eligible_support=overlap,
                conditional_support=overlap / len(eligible) if eligible else None)


def best_assignment(options, dates, gap_bounds, budget, *, require_order=True):
    """Select nonoverlapping windows, respecting the total observation budget."""
    best = None
    for choice in product(*options):
        if sum(b-a for _, a, b in choice) > budget:
            continue
        if any(a[2] > b[1] for a, b in zip(choice, choice[1:])):
            continue
        if require_order and any(not lo <= dates[b[1]]-dates[a[1]] <= hi
                                 for a, b, (lo, hi) in zip(choice, choice[1:], gap_bounds)):
            continue
        candidate = (float(np.mean([x[0] for x in choice])), tuple((a, b) for _, a, b in choice))
        if best is None or candidate < best:
            best = candidate
    return best


def interval_masks(dates, segments, minimum=3):
    """Atomic PELT windows, contiguous unions and small local boundary edits."""
    cuts = np.r_[0, np.flatnonzero(np.diff(segments)) + 1, len(dates)]
    atoms = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b-a >= minimum]
    unions = [(int(cuts[i]), int(cuts[j])) for i in range(len(cuts)-1)
              for j in range(i+1, min(i+4, len(cuts))) if cuts[j]-cuts[i] >= minimum]
    local = {(a+left, b+right) for a, b in unions
             for left in ((0,) if a == 0 else (-1, 0, 1))
             for right in ((0,) if b == len(dates) else (-1, 0, 1))
             if 0 <= a+left < b+right <= len(dates) and b+right-a-left >= minimum}
    return atoms, unions, sorted(local)


def rival_result(same, rival, gap=.02):
    if same is None:
        return 'no_same_match'
    if rival is None:
        return 'no_comparable_rival'
    if same + gap < rival:
        return 'same_class_wins'
    if rival + gap < same:
        return 'rival_wins'
    return 'tie'


def points_mask(windows, n):
    mask = np.zeros(n, dtype=bool)
    for left, right in windows:
        mask[left:right] = True
    return mask


def budget_alternatives(windows, chosen, candidates, dates, limit=8):
    """Calendar- and budget-comparable substitutes, chosen before scoring."""
    n = len(dates)
    count = int(chosen.sum())
    center = dates[chosen].mean()
    seen = {chosen.tobytes()}
    results = []
    for mask in [*candidates, *(points_mask([w], n) for w in windows)]:
        size = int(mask.sum())
        if not size or abs(size-count) > max(2, .10*n) or abs(dates[mask].mean()-center) > 35:
            continue
        key = mask.tobytes()
        if key not in seen:
            seen.add(key)
            results.append((abs(size-count), abs(dates[mask].mean()-center), key, mask))
    return [entry[-1] for entry in sorted(results, key=lambda x: x[:3])[:limit]]
