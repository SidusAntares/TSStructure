import numpy as np
import pytest

from utils.phenology_partition_quality import score_partition


def test_observed_shape_prefers_well_located_cuts_with_the_same_count():
    dates = np.arange(0., 361., 6.)
    reference = (75., 111., 183., 237., 279.)
    values = np.interp(dates, (0., *reference, 360.), (.12, .8, .8, .15, .64, .64, .13))
    aligned = score_partition(dates, values, reference)
    shifted = score_partition(dates, values, (39., 69., 147., 201., 225.))
    assert aligned.gain > .99
    assert aligned.gain > shifted.gain + .1


def test_flat_curve_has_no_evidence_for_a_peak():
    dates = np.arange(0., 361., 6.)
    assert score_partition(dates, np.full(len(dates), .5), (100., 200.)).gain == pytest.approx(0.)


def test_rejects_a_partial_peak_layout():
    with pytest.raises(ValueError, match='complete peak roles'):
        score_partition([0., 5., 10., 15.], [.1, .5, .5, .1], (8.,))
