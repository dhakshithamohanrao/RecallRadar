import numpy as np

from recallradar.alerts.alert_rules import alert_months
from recallradar.timeseries.detectors import DETECTORS, rolling_sum, window_poisson_score

RNG = np.random.default_rng(1)


def test_rolling_sum():
    assert rolling_sum(np.array([[1, 2, 3, 4]]), 3).tolist() == [[1, 3, 6, 9]]


def test_window_test_sees_growth_that_single_months_hide():
    c = np.array([[0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0] + [2, 2, 2]])
    assert window_poisson_score(c, 3)[0, -1] > window_poisson_score(c, 1)[0, -1]


def test_strongest_series_of_a_group_gets_the_only_alert():
    c = np.full((3, 4), 9)
    score = np.array([[5.0] * 4, [8.0] * 4, [6.0] * 4])
    raised = alert_months(score, c, 2, 3, cooldown=12, group=np.array([0, 0, 1]))
    assert raised.sum(axis=1).tolist() == [0, 1, 1]


def test_new_detectors_never_use_the_future():
    c = RNG.poisson(2, (40, 60))
    c[:10, 40:] += 6
    other = c.copy()
    other[:, 45:] = RNG.integers(0, 40, other[:, 45:].shape)
    group = np.repeat(np.arange(20), 2)
    for f in [*DETECTORS.values(), lambda x: window_poisson_score(x, 3), lambda x: window_poisson_score(x, 6)]:
        a, b = (alert_months(f(x), x, 2, 3, group=group)[:, :45] for x in (c, other))
        assert (a == b).all() and a.any()
