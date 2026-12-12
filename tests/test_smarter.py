import numpy as np
import pandas as pd
import pytest

from recallradar.alerts.alert_rules import known_problem, passes_fdr, shared_alerts
from recallradar.timeseries.build_series import SeriesSet
from recallradar.timeseries.detectors import (
    change_point_score,
    dispersion,
    negbin_score,
    pooled_score,
    window_poisson_score,
)
from recallradar.timeseries.exposure import exposure_ratio, recent_and_before, seasonal_factor

MONTHS = pd.period_range("2013-01", "2019-12", freq="M")
N = len(MONTHS)


def make(counts, component="Brakes"):
    n = len(counts)
    keys = pd.DataFrame({"make": "X", "model": [f"m{i}" for i in range(n)], "year_group": 2012, "issue_id": "a", "component_group": component})
    return SeriesSet(keys, MONTHS, np.asarray(counts), np.zeros((n, N), int), np.arange(n))


def smart(counts, vehicle):
    s, v = make(counts), make(vehicle)
    recent, before = recent_and_before(s.counts)
    effort = 3 * exposure_ratio(s, v) * seasonal_factor(s)
    expected, year = before / 12 * effort, np.array([m.year for m in MONTHS])
    size = dispersion(recent, expected, np.zeros(len(counts), int), year)
    return [negbin_score(recent, expected, size), pooled_score(recent, before, np.full(recent.shape, 0.3), effort), change_point_score(s.counts)]


def test_new_detectors_never_use_the_future():
    rng = np.random.default_rng(5)
    c, cut = rng.poisson(2, (60, N)), 60
    v = c + rng.poisson(6, c.shape)
    c2, v2 = c.copy(), v.copy()
    c2[:, cut:] = rng.integers(0, 40, c2[:, cut:].shape)
    v2[:, cut:] = c2[:, cut:] + 50
    for a, b in zip(smart(c, v), smart(c2, v2)):
        assert np.isfinite(a[:, :cut]).any() and np.allclose(a[:, :cut], b[:, :cut], equal_nan=True)


def test_window_counts():
    recent, before = recent_and_before(np.arange(20)[None, :])
    assert np.isnan(before[0, 13]) and recent[0, 14] == 12 + 13 + 14 and before[0, 14] == sum(range(12))


def test_growth_of_all_complaints_is_not_an_alarm_for_one_failure():
    """The car is sold more and more: every complaint doubles. That is exposure, not a defect."""
    c = np.full((1, N), 4)
    c[0, 60:] = 8
    s, v = make(c), make(c * 10)
    recent, before = recent_and_before(s.counts)
    plain = negbin_score(recent, before / 4, np.full(recent.shape, 100.0))
    fair = negbin_score(recent, before / 4 * exposure_ratio(s, v), np.full(recent.shape, 100.0))
    assert plain[0, 62] > 2.5 and fair[0, 62] < 0.5


def test_winter_peak_becomes_normal():
    c = np.full((3, N), 5)
    c[:, [i for i, m in enumerate(MONTHS) if m.month == 1]] = 20
    f = seasonal_factor(make(c))
    jan = MONTHS.get_loc(pd.Period("2018-01", "M"))
    assert f[0, jan] > 1.4 and f[0, jan + 5] < 0.9 and f[0, 0] == 1      # 2013: nothing learned yet


def test_negative_binomial_is_calmer_than_poisson_on_noisy_counts():
    c = np.random.default_rng(1).negative_binomial(1, 0.2, (300, N))
    recent, before = recent_and_before(c)
    year = np.array([m.year for m in MONTHS])
    nb = negbin_score(recent, before / 4, dispersion(recent, before / 4, np.zeros(300, int), year))[:, 40:]
    po = window_poisson_score(c, 3)[:, 40:]
    assert (nb >= 3).mean() < 0.01 < (po >= 3).mean()


def test_thin_series_borrow_from_similar_cars():
    recent, before, effort = np.array([[4]]), np.array([[0.0]]), np.array([[3.0]])
    rare = pooled_score(recent, before, np.array([[0.02]]), effort)
    common = pooled_score(recent, before, np.array([[2.0]]), effort)
    assert rare[0, 0] > common[0, 0] + 2                   # four complaints surprise more where nobody else has any


def test_change_point_fires_on_a_step_and_not_on_a_flat_line():
    c = np.full((2, N), 2)
    c[1, 50:] = 9
    s = change_point_score(c)
    assert s[0, 14:].max() < 1 < s[1, 52]


def test_fdr_keeps_accidents_out():
    rng = np.random.default_rng(0)
    p = rng.random((2000, 1))
    assert passes_fdr(-np.log10(p), np.ones((2000, 1), bool)).sum() <= 1
    p[:20] = 1e-8
    assert 20 <= passes_fdr(-np.log10(p), np.ones((2000, 1), bool)).sum() <= 26


def test_places_are_shared_and_free_places_move_on():
    grow, rank, yes = np.array([[9.0], [1.0], [0.0], [0.0]]), np.array([[0.0], [1.0], [3.0], [2.0]]), np.ones((4, 1), bool)
    few = np.array([[True], [False], [False], [False]])
    out = shared_alerts([(grow, few, 2), (rank, yes, 1)], group=np.array([0, 0, 1, 2]))
    assert out[:, 0].tolist() == [1, 0, 2, 2]             # series 1 shares the group of series 0


def test_known_problem_starts_in_the_month_of_the_announcement():
    s = make(np.ones((2, N), int))
    k = known_problem(s, pd.DataFrame({"series_id": [1], "event_date": pd.to_datetime(["2016-03-10"])}))
    assert not k[0].any() and [str(m) for m in MONTHS[k[1]][[0, -1]]] == ["2016-03", "2017-02"]


@pytest.mark.parametrize("months", [12])
def test_known_problem_agrees_with_the_grading_rule(months):
    from recallradar.alerts.alert_rules import alert_table
    from recallradar.evaluation.lead_time import earlier_step
    rng = np.random.default_rng(2)
    s = make(np.ones((30, N), int))
    e = pd.DataFrame({"series_id": rng.integers(0, 30, 40), "event_date": pd.to_datetime("2014-01-02") + pd.to_timedelta(rng.integers(0, 2000, 40), "D")})
    raised = ~known_problem(s, e, months) & (rng.random((30, N)) < 0.3)
    a = alert_table(s, raised, np.ones((30, N)))
    late = earlier_step(a, e, months)
    assert late.notna().mean() < 0.02                      # only events in the first days of the 13th month can remain


def test_the_combined_rule_keeps_places_and_skips_known_problems():
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
    from run_detection import raise_combined_alerts

    n, month = 30, MONTHS.get_loc(pd.Period("2018-06", "M"))
    c = np.full((n, N), 3)
    c[0, month] = c[1, month] = 40                            # two sudden problems that the ranking likes least
    s = make(c)
    names = ("complaints_3m", "complaints_12m", "severe_12m", "growth", "lift_vs_other_vehicles", "vehicles_with_issue")
    builder = SimpleNamespace(recent=np.full(c.shape, 9), arrays={k: np.ones(c.shape) for k in names})
    scores = np.tile(np.arange(n)[:, None] / n, (1, N))
    cfg = {"detection": {"min_recent": 3, "skip_known_months": 12, "first_year": 2018, "growth_places": 2, "cooldown_months": 0}, "evaluation": {"alerts_per_month": 5}}
    events = pd.DataFrame({"series_id": [1], "event_date": pd.to_datetime(["2018-03-15"])})
    a = raise_combined_alerts(s, scores, builder, events, cfg)
    assert a["alert_month"].min() == "2018-01" and (a.groupby("alert_month").size() <= 5).all()
    june = a[a["alert_month"] == "2018-06"].set_index("series_id")["reason"]
    assert june[0] == "fast growth" and 1 not in june.index and (june == "ranking").sum() == 3
