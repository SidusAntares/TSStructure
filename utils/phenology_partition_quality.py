"""Score fixed peak partitions against a no-peak trend on held-out observations."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import LinearConstraint, minimize


class PartitionQuality(NamedTuple):
    gain: float
    null_error: float
    partition_error: float
    fold_gains: tuple


def _huber(residuals, delta):
    magnitude = np.abs(residuals)
    quadratic = np.minimum(magnitude, delta)
    return .5 * quadratic ** 2 + delta * (magnitude - quadratic)


def _phase_design(dates, cuts):
    rel = (dates - dates[0]) / (dates[-1] - dates[0])
    if not len(cuts):
        return (np.column_stack((1 - rel, rel)),), np.empty((0, 2))

    peaks = (len(cuts) + 1) // 3
    # The two edges of a crest share one height. Valley anchors are shared by adjacent waves.
    roles = np.r_[np.tile((0, 1, 1), peaks) + np.repeat(np.arange(peaks) * 2, 3), 2 * peaks]
    basis = np.eye(2 * peaks + 1)
    heights = basis[roles]
    knots = np.r_[dates[0], cuts, dates[-1]]
    phase = np.searchsorted(cuts, dates, side='right')
    fraction = (dates - knots[phase]) / (knots[phase + 1] - knots[phase])
    curved = np.where(phase % 3 == 0, fraction ** 2,
                      np.where(phase % 3 == 2, 1 - (1 - fraction) ** 2, fraction))
    designs = tuple(heights[phase] * (1 - step[:, None]) + heights[phase + 1] * step[:, None]
                    for step in (fraction, curved))
    rises_and_falls = np.array([basis[i] - basis[j] for i in range(1, 2 * peaks, 2)
                                 for j in (i - 1, i + 1)])
    return designs, rises_and_falls


def _held_out_errors(dates, values, cuts, folds, delta):
    designs, constraints = _phase_design(dates, cuts)
    bounds = [LinearConstraint(constraints, 0, np.inf)] if len(constraints) else []
    errors = np.empty(folds)
    fold_ids = np.arange(len(dates)) % folds
    for fold in range(folds):
        train = fold_ids != fold
        observed = values[train]
        candidates = []
        for design in designs:
            training = design[train]

            def objective(levels):
                residuals = training @ levels - observed
                gradient = training.T @ np.clip(residuals, -delta, delta) / len(observed)
                return _huber(residuals, delta).mean(), gradient

            solution = minimize(
                objective, np.full(training.shape[1], np.median(observed)), jac=True,
                constraints=bounds, method='SLSQP', options={'ftol': 1e-9, 'maxiter': 100})
            if not solution.success:
                raise RuntimeError(f'Cannot fit phase heights: {solution.message}')
            # Choose the flank shape on fitting observations only.
            candidates.append((solution.fun, design[~train] @ solution.x))
        estimate = min(candidates, key=lambda item: item[0])[1]
        errors[fold] = _huber(estimate - values[~train], delta).sum()
    return errors


def score_partition(dates, values, cuts, *, folds=3):
    """Return relative robust held-out error reduction for a supplied 2/5/8-cut layout.

    Empty cuts denote the no-peak trend. The score evaluates supplied calendar
    boundaries conditionally; only phase heights and flank shape are fitted.
    """
    dates, values, cuts = (np.asarray(x, dtype=float) for x in (dates, values, cuts))
    if (any(x.ndim != 1 or not np.isfinite(x).all() for x in (dates, values, cuts))
            or len(dates) != len(values) or not 2 <= folds <= len(dates)
            or np.any(np.diff(dates) <= 0)):
        raise ValueError('Use equal-length finite observations on increasing dates and valid folds')
    if len(cuts) and (len(cuts) % 3 != 2 or np.any(np.diff(cuts) <= 0)
                      or cuts[0] <= dates[0] or cuts[-1] >= dates[-1]
                      or np.any(np.bincount(np.searchsorted(cuts, dates, side='right'),
                                            minlength=len(cuts) + 1) == 0)):
        raise ValueError('Use ordered cuts for complete peak roles, each with real observations')
    scale = max(float(np.ptp(np.quantile(values, [.1, .9]))), .02)
    values = (values - np.median(values)) / scale
    delta = .2
    null = _held_out_errors(dates, values, (), folds, delta)
    candidate = _held_out_errors(dates, values, cuts, folds, delta) if len(cuts) else null
    null_error, partition_error = null.sum() / len(dates), candidate.sum() / len(dates)
    denominator = max(null_error, 1e-8)
    fold_gains = tuple((null - candidate) / (denominator * np.bincount(np.arange(len(dates)) % folds)))
    return PartitionQuality((null_error - partition_error) / denominator, null_error,
                            partition_error, fold_gains)
