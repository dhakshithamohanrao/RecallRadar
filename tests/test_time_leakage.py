"""The most important tests: changing the future must not change an alert of the past."""
import numpy as np
import pytest

from recallradar.alerts.alert_rules import alert_months
from recallradar.timeseries.detectors import poisson_score, ratio_score

RNG = np.random.default_rng(0)
COUNTS = RNG.poisson(RNG.uniform(0.5, 8, (60, 1)), (60, 72))
COUNTS[:20, 40:44] += 15                       # planted growth, so that there are alerts to compare


@pytest.mark.parametrize("detector, threshold", [(ratio_score, 2.0), (poisson_score, 2.0)])
@pytest.mark.parametrize("cut", [20, 41, 42, 60])
def test_future_months_never_change_past_alerts(detector, threshold, cut):
    full = alert_months(detector(COUNTS), COUNTS, threshold, 3, consecutive=2)
    shuffled = COUNTS.copy()
    shuffled[:, cut:] = RNG.integers(0, 50, shuffled[:, cut:].shape)
    for other in (shuffled, COUNTS[:, :cut]):   # a different future, and no future at all
        part = alert_months(detector(other), other, threshold, 3, consecutive=2)
        assert (part[:, :cut] == full[:, :cut]).all()
    assert full.any()
