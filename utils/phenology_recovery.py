"""Recover full-view NDVI episodes and evaluate independently reviewed boundaries."""

from dataclasses import dataclass
from itertools import permutations
from math import inf

import numpy as np
from scipy.optimize import least_squares

from analysis.phenology_boundary_audit import Episode
from analysis.phenology_explanation import MIN_PEAK_SPACING


@dataclass(frozen=True)
class Candidate:
    episode: Episode
    score: float


@dataclass(frozen=True)
class Review:
    status: str
    # One tuple of five (early, late) date intervals per confirmed episode.
    events: tuple


def weak_review(episodes, dates):
    """Bracket each pseudo-boundary with the adjacent real observations."""
    def bracket(value):
        left = max(0, np.searchsorted(dates, value, side='left') - 1)
        right = min(len(dates) - 1, np.searchsorted(dates, value, side='right'))
        return float(dates[left]), float(dates[right])

    return Review('partial', tuple(tuple(bracket(edge) if edge is not None else None
                                         for edge in episode) for episode in episodes))


def project_episode(dates, wave, min_points=2):
    """Snap boundaries to observed-date gaps and require evidence in all three roles."""
    if len(dates) < 3 * min_points or not wave_in_view(dates, wave, min_points):
        return None
    gaps = np.r_[dates[0], (dates[1:] + dates[:-1]) / 2, dates[-1]]
    a, b, d, e = (int(np.argmin(abs(gaps - day))) for day in (wave.start, wave.enter, wave.leave, wave.end))
    peak = int(np.argmin(abs(dates - wave.peak)))
    if min(b - a, d - b, e - d) < min_points or not b <= peak < d:
        return None
    if np.max(np.diff(dates[a:min(e + 1, len(dates))])) > 35:
        return None
    return Episode(gaps[a], gaps[b], dates[peak], gaps[d], gaps[e])


def wave_in_view(dates, wave, minimum=2, *, include_end=True):
    return all(np.count_nonzero((dates >= left) & (dates <= right if i == 2 and include_end else dates < right)) >= minimum
               for i, (left, right) in enumerate(zip(
                   (wave.start, wave.enter, wave.leave), (wave.enter, wave.leave, wave.end))))


def _pulse(dates, center, half_high, rise, fall, amplitude):
    up = np.clip((dates - (center - half_high - rise)) / rise, 0, 1)
    down = np.clip(((center + half_high + fall) - dates) / fall, 0, 1)
    return amplitude * up * down


def _fit(dates, ndvi, wave_count):
    if wave_count == 0:
        return np.array([np.median(ndvi)])
    span = dates[-1] - dates[0]
    if len(dates) < 6 * wave_count or span < 35 * wave_count:
        return None
    low = [0.] + [dates[0], 4., 10., 10., 0.] * wave_count
    high = [1.] + [dates[-1], 45., 120., 120., 1.2] * wave_count
    base = float(np.clip(np.quantile(ndvi, .20), 0., 1.))
    if wave_count == 1:
        splits = [(np.arange(len(dates)),)]
    else:
        splits = [(np.arange(i), np.arange(i, len(dates)))
                  for i in sorted({int(len(dates) * f) for f in (.34, .5, .66)})
                  if min(i, len(dates) - i) >= 4]
    result = []
    for groups in splits:
        centers = [float(dates[group[np.argmax(ndvi[group])]]) for group in groups]
        # Constrain the two centers to opposite sides of each proposed split.
        lb, ub = low.copy(), high.copy()
        if wave_count == 2:
            cut = (dates[groups[0][-1]] + dates[groups[1][0]]) / 2
            ub[1], lb[6] = cut, cut
            if cut - dates[0] < 16 or dates[-1] - cut < 16:
                continue
        x0 = [base]
        for center, group in zip(centers, groups):
            x0.extend((center, 11., 37., 37., np.clip(np.max(ndvi[group]) - base, .01, 1.)))
        def residual(params):
            errors = _predict(dates, params) - ndvi
            if wave_count == 2:
                c1, h1, _, f1, _ = params[1:6]
                c2, h2, r2, _, _ = params[6:11]
                overlap = max(0., c1 + h1 + f1 - (c2 - h2 - r2))
                spacing = max(0., MIN_PEAK_SPACING - (c2 - c1))
                errors = np.r_[errors, .01 * overlap, .01 * spacing]
            return errors

        optimum = least_squares(residual,
                                x0, bounds=(lb, ub), loss='soft_l1', f_scale=.04, max_nfev=65)
        result.append(optimum)
    return min(result, key=lambda fit: fit.cost).x if result else None


def _predict(dates, params):
    result = np.full(len(dates), params[0])
    for wave in params[1:].reshape(-1, 5):
        result += _pulse(dates, *wave)
    return result


def _observed_waves(dates, params):
    if params is None:
        return ()
    result = []
    for center, high, rise, fall, _ in params[1:].reshape(-1, 5):
        wave = project_episode(dates, Episode(center - high - rise, center - high,
                                              center, center + high, center + high + fall))
        if wave is not None:
            result.append(wave)
    return tuple(sorted(result, key=lambda wave: wave.peak))


def compatible(a, b):
    if a.peak > b.peak:
        a, b = b, a
    return a.end <= b.start and b.peak - a.peak >= MIN_PEAK_SPACING


def fit_candidates(dates, ndvi):
    """Compare zero/one/two asymmetric pulses by time-blocked prediction error."""
    dates, ndvi = np.asarray(dates, dtype=float), np.asarray(ndvi, dtype=float)
    one = _observed_waves(dates, _fit(dates, ndvi, 1)) if len(dates) >= 6 else ()
    two = _observed_waves(dates, _fit(dates, ndvi, 2)) if len(dates) >= 12 else ()
    paired = len(two) == 2 and compatible(*two)
    if not one and not paired:
        return ()
    losses = [[], [], []]
    folds = np.arange(len(dates)) // 2 % 3
    for fold in range(3):
        train = folds != fold
        for k in range(3 if paired else 2):
            params = _fit(dates[train], ndvi[train], k)
            if params is None:
                losses[k].append(inf)
                continue
            residual = (_predict(dates[~train], params) - ndvi[~train]) / .04
            losses[k].extend(np.hypot(1., residual) - 1.)
    level, single = map(np.mean, losses[:2])
    first_score = float(level - single)
    if paired:
        pair = np.mean(losses[2])
        gain = min(first_score, float(single - pair))
        if np.isfinite(gain) and gain > 0:
            anchor = one[0].peak if one else two[0].peak
            first, second = sorted(two, key=lambda wave: abs(wave.peak - anchor))
            return Candidate(first, first_score), Candidate(second, gain)
    return (Candidate(one[0], first_score),) if one and np.isfinite(first_score) else ()


def accept_candidates(candidates, threshold):
    """Accept the best available episode and at most one compatible episode."""
    accepted = []
    for item in sorted(candidates, key=lambda c: -c.score):
        if item.score >= threshold and all(compatible(item.episode, a) for a in accepted):
            accepted.append(item.episode)
        if len(accepted) == 2:
            break
    return tuple(sorted(accepted, key=lambda wave: wave.peak))


def event_matches(waves, references, peak_slack=0.):
    """Match each predicted peak and independent reference peak at most once."""
    choices = []
    for order in permutations(range(len(references)), min(len(waves), len(references))):
        for prediction in permutations(range(len(waves)), len(order)):
            pairs, error = [], 0.
            for i, j in zip(prediction, order):
                lo, hi = references[j][2]
                if lo - peak_slack <= waves[i].peak <= hi + peak_slack:
                    pairs.append((i, j))
                    error += abs(waves[i].peak - (lo + hi) / 2)
            choices.append((len(pairs), -error, pairs))
    return max(choices, key=lambda x: x[:2])[2]


def score_threshold(pairs, false_extra_cap, *, minimum=-inf, peak_slack=0.):
    """Choose the best calibration recall under an observed extra-wave budget."""
    complete = [(r, c) for r, c in pairs if r.status == 'complete']
    negatives = sum(len(r.events) < 2 for r, _ in complete)
    if not negatives or not any(len(r.events) == 2 for r, _ in complete):
        raise ValueError('Calibration needs complete reviews of two-wave and zero/one-wave parcels')
    thresholds = {minimum, inf, *(c.score for _, items in complete for c in items if c.score >= minimum)}
    best = None
    for threshold in thresholds:
        predictions = [(r.events, accept_candidates(items, threshold)) for r, items in complete]
        false_extra = sum(len(waves) > len(events) for events, waves in predictions if len(events) < 2)
        if false_extra / negatives <= false_extra_cap:
            correct_two = sum(len(event_matches(waves, events, peak_slack)) == 2
                              for events, waves in predictions if len(events) == 2)
            matched = sum(len(event_matches(waves, events, peak_slack)) for events, waves in predictions)
            key = (correct_two, matched, -false_extra, threshold)
            if best is None or key > best:
                best = key
    return best[-1]
