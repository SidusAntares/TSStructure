"""Peak-first calendar cuts for one irregular NDVI profile."""

from typing import NamedTuple

import numpy as np
from scipy.signal import find_peaks, peak_prominences


class PeakPartition(NamedTuple):
    peaks: tuple
    cuts: tuple


class _Crest(NamedTuple):
    peak: int
    first: int
    last: int
    prominence: float
    noise: float


def observation_blocks(dates):
    if len(dates) < 2:
        return [np.arange(len(dates))]
    gaps = np.diff(dates)
    return np.split(np.arange(len(dates)), np.flatnonzero(gaps > max(35., 4*np.median(gaps)))+1)


def observed_trend(dates, values, radius=12.):
    """Smooth at actual acquisition dates, without interpolating any long gap."""
    days, ndvi = np.asarray(dates), np.asarray(values)
    trend = np.empty(len(days), dtype=float)
    for block in observation_blocks(days):
        guide = ndvi.astype(float, copy=True)
        if len(block) >= 3:
            left, middle, right = block[:-2], block[1:-1], block[2:]
            support = np.minimum(ndvi[left],ndvi[right])
            drop = support-ndvi[middle]
            # One isolated low observation cannot establish an intervening valley.
            isolated = ((days[middle]-days[left] <= 24.) & (days[right]-days[middle] <= 24.) &
                        (drop > .04+2.*abs(ndvi[right]-ndvi[left])))
            guide[middle[isolated]] = support[isolated]
        for i in block:
            neighbors = block[abs(days[block]-days[i]) <= radius]
            trend[i] = np.quantile(guide[neighbors], .60)
    return trend


def _crest_candidates(days, ndvi, trend, block, merge_days, high_fraction):
    def local_noise(i):
        local = block[abs(days[block]-days[i]) <= 60.]
        return max(.02, 1.48*np.median(np.abs(ndvi[local]-trend[local])))

    local_maxima = find_peaks(trend[block])[0]
    prominence = peak_prominences(trend[block],local_maxima)[0]
    peaks = [i for i, amplitude in zip(block[local_maxima],prominence) if amplitude >= local_noise(i)]
    if not peaks:
        return ()
    groups = [[peaks[0]]]
    for p in peaks[1:]:
        previous = groups[-1][-1]
        distance = days[p]-days[previous]
        dip = min(trend[previous],trend[p])-trend[previous:p+1].min()
        if distance <= merge_days or (distance <= 2*merge_days and dip <= max(local_noise(previous),local_noise(p))):
            groups[-1].append(p)
        else:
            groups.append([p])

    result = []
    for group in groups:
        p = max(group, key=lambda i: (trend[i], ndvi[i]))
        shoulders = block[abs(days[block]-days[p]) <= 130.]
        left_side = shoulders[shoulders < group[0]]
        right_side = shoulders[shoulders > group[-1]]
        if not len(left_side) or not len(right_side):
            continue
        lo = int(left_side[np.argmin(trend[left_side])])
        hi = int(right_side[np.argmin(trend[right_side])])
        floor = max(trend[lo],trend[hi])
        strength = trend[p]-floor
        noise = local_noise(p)
        if strength < 1.5*noise:
            continue
        bound = floor+high_fraction*strength
        first = min(i for i in group if trend[i] >= bound)
        last = max(i for i in group if trend[i] >= bound)
        while first > lo+1 and trend[first-1] >= bound:
            first -= 1
        while last < hi-1 and trend[last+1] >= bound:
            last += 1
        supported = np.flatnonzero(ndvi[first:last+1] >= bound)+first
        if len(supported) < 2:
            continue
        peak = max(supported, key=lambda i: (trend[i], ndvi[i], -abs(days[i]-days[p])))
        result.append(_Crest(peak,first,last,strength,noise))
    return tuple(result)


def stage_counts(dates, cuts):
    """Project fixed calendar cuts, retaining the identity of empty windows."""
    return np.bincount(np.searchsorted(cuts, dates, side='right'), minlength=len(cuts)+1)


def peak_partition(dates, values, *, merge_days=30., high_fraction=.65, radius=12.):
    """Return two crest edges per peak and one valley edge between two peaks."""
    days, ndvi = np.asarray(dates, dtype=float), np.asarray(values, dtype=float)
    if (len(days) != len(ndvi) or not np.isfinite(days).all() or not np.isfinite(ndvi).all()
            or np.any(np.diff(days) <= 0) or not 0 < high_fraction < 1 or radius <= 0 or merge_days < 0):
        raise ValueError('Use strictly increasing observed dates, finite NDVI and valid peak parameters')
    if len(days) < 4:
        return PeakPartition((), ())
    trend = observed_trend(days, ndvi, radius)
    crests = [c for block in observation_blocks(days)
              for c in _crest_candidates(days, ndvi, trend, block, merge_days, high_fraction)]
    if not crests:
        return PeakPartition((), ())
    gaps = (days[1:]+days[:-1])/2
    main = max(crests, key=lambda crest: crest.prominence)
    pairs = []
    for partner in crests:
        if partner == main:
            continue
        # A secondary crest must be compatible with the strongest supported one.
        a,b = sorted((main, partner), key=lambda crest: crest.peak)
        # Both flanks between the high windows must have a real observation.
        if b.first-a.last < 3:
            continue
        middle = np.arange(a.last+1,b.first)
        minimum = trend[middle].min()
        if min(trend[a.peak]-minimum,trend[b.peak]-minimum) < 1.5*max(a.noise,b.noise):
            continue
        low_days = days[middle[trend[middle] <= minimum+min(a.noise,b.noise)]]
        valid = np.arange(a.last+1,b.first-1)
        separator = gaps[valid[np.argmin(abs(gaps[valid]-np.median(low_days)))]]
        cuts = (gaps[a.first-1],gaps[a.last],separator,gaps[b.first-1],gaps[b.last])
        pairs.append((partner.prominence, PeakPartition((days[a.peak],days[b.peak]),cuts)))
    if pairs:
        return max(pairs, key=lambda option: option[0])[1]
    return PeakPartition((days[main.peak],),(gaps[main.first-1],gaps[main.last]))
