"""Common peak-window proposals and ordered partitions on real observations."""

from typing import NamedTuple

import numpy as np


class Layout(NamedTuple):
    cuts: tuple
    score: float
    supported: bool


def calendar_cuts(days, cuts):
    gaps = (days[:-1] + days[1:]) / 2.
    return tuple(float(gaps[i - 1]) for i in cuts)


def project_layout(full_dates, cuts, observed_dates):
    projected = tuple(map(int, np.searchsorted(observed_dates, calendar_cuts(full_dates, cuts))))
    if (not projected or projected[0] < 1 or projected[-1] >= len(observed_dates)
            or any(a >= b for a, b in zip(projected, projected[1:]))):
        return None
    return projected


def wave_roles(cuts, size):
    """Return rise, crest, and fall endpoints for each peak in a legal layout."""
    return tuple(tuple(zip(edges, edges[1:])) for edges in
                 zip((0, *cuts[2::3]), cuts[::3], cuts[1::3], (*cuts[2::3], size)))


def _ranked_windows(signal, limit):
    n = len(signal)
    low, high = np.quantile(signal, [.1, .9])
    width = max(float(high - low), 1e-6)
    level = np.clip((signal - low) / width, -.2, 1.2)
    padded = np.pad(level, 1, mode='edge')
    level = np.median(np.lib.stride_tricks.sliding_window_view(padded, 3), axis=-1)
    prefix = np.r_[0., level.cumsum()]
    left, right = np.triu_indices(n - 1, 1)
    left, right = left + 1, right + 1
    flank = max(3, int(.12 * n))
    starts, stops = np.maximum(0, left - flank), np.minimum(n, right + flank)
    crest = (prefix[right] - prefix[left]) / (right - left)
    before = (prefix[left] - prefix[starts]) / (left - starts)
    after = (prefix[stops] - prefix[right]) / (stops - right)
    contrast = crest - np.maximum(before, after)
    # Prefer a persistent high window when contrasts tie. Dates never enter this score.
    strength = contrast * np.sqrt((right - left) / (right - left + 2))
    eligible = (contrast >= .10) & (width > 1e-5)
    selected = []
    for idx in np.argsort(-strength, kind='stable'):
        l, r = int(left[idx]), int(right[idx])
        if any(abs(l - a) <= 1 and abs(r - b) <= 1 for a, b, *_ in selected):
            continue
        selected.append((l, r, float(strength[idx]), bool(eligible[idx]), float(crest[idx])))
        if len(selected) == limit:
            break
    return sorted(selected), (level[:-1] + level[1:]) / 2


def _paths(signal, limit, alternatives):
    windows, valleys = _ranked_windows(signal, limit)
    states, results = [], []
    for j, (left, right, score, good, high) in enumerate(windows):
        single = Layout((left, right), score, good)
        best = {1: [single]}
        if good:
            for i, (_, prev_right, _, prev_good, prev_high) in enumerate(windows[:j]):
                if not prev_good or prev_right + 1 >= left:
                    continue
                gap = prev_right + 1 + int(np.argmin(valleys[prev_right:left - 1]))
                depth = min(prev_high, high) - valleys[gap - 1]
                if depth < .10:
                    continue
                for count, paths in states[i].items():
                    best.setdefault(count + 1, []).extend(
                        Layout((*p.cuts, gap, left, right), p.score + score + .25 * depth, True)
                        for p in paths
                    )
        states.append({count: sorted(paths, key=lambda p: p.score, reverse=True)[:alternatives]
                       for count, paths in best.items()})
        results.extend(p for paths in states[-1].values() for p in paths)
    return results


def partition_candidates(curves, *, windows=28, per_count=4):
    if not curves or len(curves[0]) < 3:
        return ()
    # Either waveform can propose a layout. Both trained scorers receive the same union.
    retained = {}
    for curve in curves:
        paths = _paths(np.asarray(curve), windows, per_count)
        for size in sorted({len(p.cuts) for p in paths}):
            options = [p for p in paths if len(p.cuts) == size and p.supported]
            if size == 2 and not options:
                options = [max((p for p in paths if len(p.cuts) == 2), key=lambda p: p.score)]
            kept = []
            for option in sorted(options, key=lambda p: p.score, reverse=True):
                if any(all(abs(a - b) <= 1 for a, b in zip(p.cuts, option.cuts)) for p in kept):
                    continue
                kept.append(option)
                old = retained.get(option.cuts)
                if old is None or (option.supported, option.score) > (old.supported, old.score):
                    retained[option.cuts] = option
                if len(kept) == per_count:
                    break
    layouts = tuple(retained.values())
    supported = tuple(p for p in layouts if p.supported)
    return supported or (max(layouts, key=lambda p: p.score),)
