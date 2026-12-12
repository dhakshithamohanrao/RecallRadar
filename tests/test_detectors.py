import numpy as np
import pandas as pd

from recallradar.alerts.alert_rules import alert_months, alert_table
from recallradar.timeseries.build_series import SeriesSet, build_series
from recallradar.timeseries.detectors import poisson_score, ratio_score, trailing_mean

FLAT = [2] * 30
SPIKE = [2] * 20 + [12, 14, 15] + [2] * 7


def test_expected_excludes_the_current_month():
    e = trailing_mean(np.array([[1] * 12 + [100, 1]]))
    assert np.isnan(e[0, :12]).all() and e[0, 12] == 1 and e[0, 13] == (11 + 100) / 12


def test_expected_has_a_floor_for_quiet_series():
    assert trailing_mean(np.zeros((1, 14)))[0, 12] == 0.5


def test_flat_series_is_quiet_and_a_spike_is_found():
    c = np.array([FLAT, SPIKE])
    for score, threshold in ((ratio_score(c), 3), (poisson_score(c), 2)):
        raised = alert_months(score, c, threshold, min_count=5)
        assert not raised[0].any()
        assert np.flatnonzero(raised[1]).tolist() == [20]


def test_two_consecutive_months_alert_one_month_later():
    c = np.array([SPIKE])
    raised = alert_months(poisson_score(c), c, 2, min_count=5, consecutive=2)
    assert np.flatnonzero(raised[0]).tolist() == [21]


def test_cooldown_gives_one_alert_per_episode():
    c = np.array([[1] * 12 + [9] * 30])
    raised = alert_months(np.full(c.shape, 5.0), c, 2, min_count=5, cooldown=12)
    assert np.flatnonzero(raised[0]).tolist() == [12, 25, 38]


def test_alert_is_dated_after_the_month_ends():
    months = pd.period_range("2020-01", periods=3, freq="M")
    s = SeriesSet(pd.DataFrame({"make": ["X"]}), months, np.array([[0, 0, 9]]), np.array([[0, 0, 1]]))
    a = alert_table(s, np.array([[False, False, True]]), np.ones((1, 3)))
    assert a.loc[0, "alert_date"] == pd.Timestamp("2020-04-01") and a.loc[0, "severe"] == 1


def test_series_counts_and_year_bins():
    c = pd.DataFrame({"make": "X", "model": "Y", "model_year": pd.array([2018, 2019, 2020], dtype="Int64"),
                      "g": "Brakes", "received_date": pd.to_datetime(["2020-01-05", "2020-01-20", "2020-03-01"]),
                      "crash": [True, False, False], "fire": False, "injured": 0, "deaths": 0})
    cfg = {"series": {"year_bin": 2, "first_month": "2020-01", "last_month": "2020-03"}}
    s = build_series(c, "g", cfg)
    assert s.keys["year_group"].tolist() == [2018, 2020]
    assert s.counts.tolist() == [[2, 0, 0], [0, 0, 1]] and s.severe.tolist() == [[1, 0, 0], [0, 0, 0]]
