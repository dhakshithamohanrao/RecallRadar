import numpy as np
import pandas as pd

from recallradar.clustering.assign_new import UNASSIGNED
from recallradar.clustering.reduce_cluster import unit
from recallradar.clustering.refit import assign_growing, grow_catalogue, link, past_window

WHEN = pd.Timestamp("2022-04-01")
AXIS = np.eye(4, dtype=np.float32)
OLD = pd.DataFrame({"issue_id": ["a"], "component_group": ["Brakes"], "seed_size": [50], "born": [pd.Timestamp("2022-01-01")]})


def complaints(dates):
    n = len(dates)
    return pd.DataFrame({"odi_no": [str(i) for i in range(n)], "received_date": pd.to_datetime(dates), "component_group": "Brakes", "component_groups": "Brakes",
                         "is_recall_notice": False, "is_duplicate": False, "is_short": False, "is_english": True})


def test_a_refit_never_sees_complaints_from_its_own_quarter_or_later():
    c = complaints(["2017-12-31", "2018-04-01", "2022-03-31", "2022-04-01", "2023-01-01"])
    assert past_window(c, WHEN, 4)["odi_no"].tolist() == ["1", "2"]


def test_clusters_are_linked_by_meaning_within_a_component():
    clusters = pd.DataFrame({"component_group": ["Brakes", "Brakes", "Seats"], "seed_size": [30, 20, 10]})
    centres = unit(np.array([[1, 0.2, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float32))
    assert link(clusters, centres, OLD, AXIS[:1], 0.8).tolist() == [0, -1, -1]


def test_twins_of_one_refit_become_one_new_issue():
    clusters = pd.DataFrame({"component_group": "Brakes", "seed_size": [20, 30]})
    centres = unit(np.array([[0, 1, 0.1, 0], [0, 1, 0, 0]], dtype=np.float32))
    issues, centroids, where = grow_catalogue(OLD, AXIS[:1], clusters, centres, WHEN, 0.8)
    assert len(issues) == 2 == len(centroids) and where.tolist() == [1, 1] and issues["seed_size"].tolist() == [50, 30]


def test_later_complaints_and_issues_never_change_an_earlier_label():
    c = complaints(["2021-05-01", "2022-02-01", "2022-05-01", "2022-08-01"])
    v = unit(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32))
    both = pd.concat([OLD, pd.DataFrame({"issue_id": ["b", "c"], "component_group": "Brakes", "seed_size": 20,
                                         "born": pd.to_datetime(["2022-04-01", "2022-07-01"])})], ignore_index=True)
    quarters = [pd.Timestamp("2022-01-01"), WHEN, pd.Timestamp("2022-07-01")]
    now = assign_growing(c, v, both, AXIS[:3], quarters, 0.6)["issue_id"].tolist()
    assert now == ["a", "b", "b", "c"]                   # complaint 1 is filled in when issue b is born
    before = assign_growing(c[:3], v[:3], both[:2], AXIS[:2], quarters[:2], 0.6)["issue_id"].tolist()
    assert before == now[:3]
    assert assign_growing(c[:2], v[:2], OLD, AXIS[:1], quarters[:1], 0.6)["issue_id"].tolist() == ["a", UNASSIGNED]
