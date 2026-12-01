from types import SimpleNamespace

import numpy as np

from utils import phenology_rule_scoring as scoring
from utils.phenology_peak_cuts import peak_partition


def test_quality_ranking_preserves_the_observed_dominant_crest(monkeypatch):
    days = np.arange(0., 361., 5.)
    values = np.interp(days, [0, 55, 90, 130, 175, 220, 265, 290, 325, 360],
                       [.12, .25, .82, .76, .16, .15, .55, .54, .12, .12])
    original = peak_partition(days, values)
    assert len(original.cuts) == 5
    anchor = original.peaks[0]

    def prefer_late_only(dates, signal, cuts):
        gain = float(len(cuts) == 2 and cuts[0] > 220.)
        return SimpleNamespace(gain=gain, fold_gains=(gain,) * 3)

    monkeypatch.setattr(scoring, 'score_partition', prefer_late_only)
    cuts, _ = scoring.quality_ranked_cuts(days, values)
    assert any(a <= anchor < b for a, b in zip(cuts[::3], cuts[1::3]))


def test_flat_series_produces_only_one_fallback_crest():
    days = np.arange(0., 361., 10.)
    cuts, quality = scoring.quality_ranked_cuts(days, np.full(len(days), .4))
    assert len(cuts) == 2
    assert abs(quality.gain) < 1e-8
