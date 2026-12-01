"""Rank fixed phenology layouts while protecting supported main crests."""

import numpy as np

from utils.phenology_partition_quality import score_partition
from utils.phenology_peak_cuts import peak_partition
from utils.structured_phenology import calendar_cuts, partition_candidates


def quality_ranked_cuts(dates, values):
    """Return a supported main-crest layout, with extra crests accepted by held-out fit."""
    dates, values = np.asarray(dates, dtype=float), np.asarray(values, dtype=float)
    original = peak_partition(dates, values)
    if len(dates) < 3:
        raise ValueError('At least three observations are required for a single-crest layout')
    layouts = {p.cuts for radius in (8., 18., 24.) if (p := peak_partition(dates, values, radius=radius)).cuts}
    layouts.update(calendar_cuts(dates, p.cuts) for p in partition_candidates((values,), per_count=3))
    if original.peaks:
        crests = list(zip(original.cuts[::3], original.cuts[1::3], original.peaks))
        left, right, center = max(crests, key=lambda window: np.median(
            values[(dates >= window[0]) & (dates < window[1])]))
        in_crest = (dates >= left) & (dates < right)
        high = dates[in_crest & (values >= np.median(values[in_crest]))]
        layouts.update((original.cuts, (left, right)))
        layouts = {cuts for cuts in layouts if any(
            a <= center < b and 2 * np.count_nonzero((high >= a) & (high < b)) >= len(high)
            for a, b in zip(cuts[::3], cuts[1::3])
        )}

    best_by_count = {}
    for cuts in sorted(layouts):
        quality = score_partition(dates, values, cuts)
        previous = best_by_count.get(len(cuts))
        if previous is None or quality.gain > previous[1].gain:
            best_by_count[len(cuts)] = (cuts, quality)

    selected_cuts, selected_quality = best_by_count[2]
    for count in sorted(best_by_count):
        if count <= 2:
            continue
        cuts, quality = best_by_count[count]
        increment = (count - len(selected_cuts)) // 3
        improvement = np.asarray(quality.fold_gains) - selected_quality.fold_gains
        if (improvement > .02 * increment).all():
            selected_cuts, selected_quality = cuts, quality
    return selected_cuts, selected_quality
