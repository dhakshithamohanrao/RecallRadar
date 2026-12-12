import numpy as np
import pandas as pd

from recallradar.alerts.alert_rules import top_alerts
from recallradar.alerts.risk_model import FeatureBuilder, label_months, walk_forward_scores
from recallradar.alerts.severity import severity_score
from recallradar.evaluation.citations import citing_complaints, recall_issues
from recallradar.timeseries.build_series import SeriesSet

MONTHS = pd.period_range("2013-01", "2019-12", freq="M")
RNG = np.random.default_rng(3)


def make(counts):
    n = len(counts)
    keys = pd.DataFrame({"make": "X", "model": [f"m{i}" for i in range(n)], "year_group": 2012, "issue_id": np.where(np.arange(n) % 2, "a", "b"),
                         "component_group": "Brakes"})
    return SeriesSet(keys, MONTHS, counts, counts // 4), SeriesSet(keys[["make", "model", "year_group"]], MONTHS, counts * 3, counts)


COUNTS = RNG.poisson(RNG.uniform(1, 6, (300, 1)), (300, len(MONTHS)))
EVENTS = pd.DataFrame({"series_id": RNG.integers(0, 300, 400), "event_date": pd.to_datetime("2013-06-15") + pd.to_timedelta(RNG.integers(0, 2300, 400), "D")})


def scores(counts, events):
    s, v = make(counts)
    return walk_forward_scores(FeatureBuilder(s, v, events, events), s, lambda d: events[events.event_date < d], range(2016, 2020))[0]


def test_learned_scores_never_use_the_future():
    """Neither later complaints nor later recalls may change an earlier score."""
    cut = MONTHS.get_loc(pd.Period("2018-01", "M"))
    counts, events = COUNTS.copy(), EVENTS[EVENTS.event_date < "2018-01-01"]
    counts[:, cut:] = RNG.integers(0, 30, counts[:, cut:].shape)
    a, b = scores(COUNTS, EVENTS)[:, :cut], scores(counts, events)[:, :cut]
    assert np.isfinite(a).any() and np.allclose(a, b, equal_nan=True)


def test_labels_cover_the_year_before_an_event():
    s, _ = make(COUNTS)
    lab = label_months(s, pd.DataFrame({"series_id": [4], "event_date": pd.to_datetime(["2016-07-10"])}))
    on = MONTHS[lab[4]]
    assert (str(on[0]), str(on[-1]), lab.sum()) == ("2015-07", "2016-06", 12)


def test_monthly_budget_group_and_cooldown():
    score = np.tile(np.array([[3.0], [2.0], [1.0]]), (1, 4))
    out = top_alerts(score, np.ones((3, 4), bool), 1, cooldown=12, group=np.array([0, 0, 1]))
    assert out.astype(int).tolist() == [[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]]


def test_severity_rewards_serious_complaints():
    s = severity_score(pd.Series([0, 5]), pd.Series([10, 10]), pd.Series([2.0, 2.0]))
    assert 0 <= s[0] < s[1] <= 100


def test_recall_is_linked_to_the_issue_owners_cite_it_for():
    c = pd.DataFrame({"odi_no": list("12345"), "received_date": pd.Timestamp("2020-01-01"), "mentions_campaign": True, "is_duplicate": False,
                      "is_short": False, "is_recall_notice": [False] * 4 + [True], "text": ["Rolled away. NHTSA campaign number 18V471000"] * 5})
    a = pd.DataFrame({"odi_no": list("12345"), "issue_id": ["park", "park", "park", "other", "park"]})
    r = pd.DataFrame({"campaign_no": ["18V471000"], "component_groups": ["Transmission"]})
    cit = citing_complaints(c, a, {"18V471000"})
    assert len(cit) == 4                                     # the pure recall notice does not count
    assert recall_issues(cit, pd.Series({"park": "Transmission", "other": "Seats"}), r)["issue_id"].tolist() == ["park"]
