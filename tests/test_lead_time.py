import numpy as np
import pandas as pd

from recallradar.evaluation.baselines import detectable_recalls
from recallradar.evaluation.lead_time import alert_outcomes, recall_outcomes
from recallradar.evaluation.match_recalls import match_events
from recallradar.evaluation.metrics import bootstrap_ci, summarise
from recallradar.timeseries.build_series import SeriesSet

RECALLS = pd.DataFrame({"campaign_no": ["EARLY", "LATE", "MISSED", "TOO_OLD"],
                        "recall_date": pd.to_datetime(["2022-06-01"] * 4)})
PAIRS = pd.DataFrame({"event_id": RECALLS.campaign_no, "event_date": RECALLS.recall_date,
                      "series_id": [0, 1, 2, 3]})
ALERTS = pd.DataFrame({"series_id": [0, 0, 1, 3],
                       "alert_date": pd.to_datetime(["2022-03-02", "2022-05-01", "2022-08-01", "2018-01-01"])})


def test_lead_time_and_outcomes():
    r = recall_outcomes(RECALLS, PAIRS, ALERTS).set_index("campaign_no")
    assert r["outcome"].to_dict() == {"EARLY": "early", "LATE": "late", "MISSED": "missed",
                                      "TOO_OLD": "missed"}
    assert r.loc["EARLY", "lead_weeks"] == 13          # first alert, 91 days before
    assert r.loc["LATE", "lead_weeks"] < 0


def test_alert_on_the_recall_day_is_not_early():
    a = pd.DataFrame({"series_id": [0], "alert_date": pd.to_datetime(["2022-06-01"])})
    assert recall_outcomes(RECALLS, PAIRS, a).loc[0, "outcome"] == "late"


def test_alert_is_confirmed_only_by_a_later_event_within_a_year():
    assert alert_outcomes(ALERTS, PAIRS).tolist() == [True, True, False, False]


def test_matching_needs_make_model_years_and_component():
    keys = pd.DataFrame({"make": ["F", "F", "F", "G"], "model": ["A", "A", "A", "A"],
                         "year_group": [2018, 2020, 2018, 2018],
                         "component_group": ["Brakes", "Brakes", "Steering", "Brakes"]})
    ev = pd.DataFrame({"campaign_no": ["R"], "recall_date": pd.to_datetime(["2022-01-01"]), "make": "F",
                       "model": "A", "year_from": pd.array([2019], dtype="Int64"),
                       "year_to": pd.array([2019], dtype="Int64"), "component_groups": "Brakes|Other"})
    assert match_events(ev, keys, "campaign_no", "recall_date", 2)["series_id"].tolist() == [0]


def test_summary_numbers():
    r = summarise(recall_outcomes(RECALLS, PAIRS, ALERTS), pd.Series([True, True, False, False]), 2, 50)
    assert r["coverage"] == 0.25 and r["late"] == 1 and r["missed"] == 2
    assert r["false_alarm_rate"] == 0.5 and r["alerts_per_month"] == 2


def test_bootstrap_interval_contains_the_mean():
    lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo < 0.5 < hi and np.isnan(bootstrap_ci([])[0])


def test_detectable_recall_needs_complaints_before_it():
    counts = np.array([[0, 3, 3, 0, 9], [0, 0, 1, 0, 9]])
    s = SeriesSet(None, pd.period_range("2022-01", periods=5, freq="M"), counts, counts)
    pairs = pd.DataFrame({"event_id": ["A", "B"], "event_date": pd.to_datetime(["2022-04-15"] * 2),
                          "series_id": [0, 1]})
    assert detectable_recalls(s, pairs, 5) == {"A"}      # the 9 complaints came after the recall
