import numpy as np
import pandas as pd
import pytest

from recallradar.evaluation.injection import choose_sites, found_after, plant
from recallradar.evaluation.metrics import bootstrap_ci, cluster_bootstrap_ci, holm, mcnemar
from recallradar.timeseries.build_series import SeriesSet

MONTHS = pd.period_range("2020-01", "2022-12", freq="M")


def make(n=6, level=0):
    keys = pd.DataFrame({"make": "X", "model": [f"m{i}" for i in range(n)], "year_group": 2016, "component_group": "Brakes", "issue_id": "a"})
    return SeriesSet(keys, MONTHS, np.full((n, 36), level, dtype=np.int32), np.zeros((n, 36), dtype=np.int32), np.arange(n))


def test_mcnemar_counts_only_the_disagreements():
    a, b = [1, 1, 1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 1]
    only_a, only_b, p = mcnemar(a, b)
    assert (only_a, only_b) == (6, 0) and p == pytest.approx(2 / 2 ** 6)
    assert mcnemar(a, a)[2] == 1


def test_holm_is_stricter_than_the_raw_values_and_keeps_the_order():
    assert holm([0.01, 0.04, 0.03]).round(3).tolist() == [0.03, 0.06, 0.06]


def test_cluster_interval_is_wider_when_a_make_behaves_as_one():
    make_id = np.repeat(np.arange(10), 50)
    same = np.repeat(np.random.default_rng(1).integers(0, 2, 10), 50)
    low, high = bootstrap_ci(same)
    c_low, c_high = cluster_bootstrap_ci(same, make_id)
    assert c_high - c_low > 3 * (high - low)


def test_planting_leaves_the_original_alone_and_adds_only_after_the_start():
    s = make()
    p = plant(s, np.array([2]), np.array([30]), np.array([[1, 2, 3, 4, 5, 6, 7, 8]]), np.zeros((1, 8), dtype=int))
    assert s.counts.sum() == 0 and p.counts[2, :30].sum() == 0
    assert p.counts[2, 30:].tolist() == [1, 2, 3, 4, 5, 6]          # cut off at the end of the data


def test_delay_counts_from_the_first_month_of_the_defect():
    raised = np.zeros((3, 36), dtype=bool)
    raised[0, 12], raised[1, 5] = True, True                        # series 1 fired before its defect
    d = found_after(raised, np.array([0, 1, 2]), np.array([10, 10, 10]))
    assert d[0] == 3 and np.isnan(d[1:]).all()


def test_sites_are_quiet_and_used_once():
    s = make(8)
    s.counts[0] = 5
    site = choose_sites(s, make(8, level=2), make(8), "2021-06", "2021-12", np.random.default_rng(0))
    assert 0 not in site["series_id"].tolist() and site["series_id"].is_unique and len(site) == 7


def test_label_files_are_complete_and_graded_fairly():
    from recallradar.evaluation.labels import NOTHING, agreement, grade, read_labels
    from recallradar.utils.paths import resolve
    folder = resolve("data/labelled")
    todo = pd.read_csv(folder / "test_set.csv", dtype={"odi_no": str})
    ai = read_labels(folder)["ai_assistant"]
    assert len(todo) == 200 and ai.index.tolist() == todo["odi_no"].tolist()
    assert agreement(ai["component"], ai["component"])["kappa"] == 1
    labels = pd.DataFrame({"component": ["Brakes", "Steering", NOTHING]}, index=["1", "2", "3"])
    pred = pd.DataFrame({"odi_no": ["1", "2", "3"], "component_group": ["Brakes", "Brakes", "Seats"],
                         "component_groups": ["Brakes", "Brakes|Steering", "Seats"], "m": ["Seats", "Steering", "Seats"]})
    g = grade(labels, pred, ["m"])
    assert g["complaints"].eq(2).all() and g["right"].tolist() == [0.5, 1.0, 0.5]     # unclear texts are left out


def test_labelling_page_offers_every_component_and_hides_the_answers():
    from streamlit.testing.v1 import AppTest

    from recallradar.evaluation.labels import NOTHING
    from recallradar.utils.config import load_config
    from recallradar.utils.paths import resolve
    at = AppTest.from_file(str(resolve("tools/label_complaints.py")), default_timeout=30).run()
    names = {g["name"] for g in load_config("config/components.yaml")["groups"]} - {"Child seats"}
    assert not at.exception
    assert at.success or set(at.pills[0].options) == names | {NOTHING}
    assert "component" not in pd.read_csv(resolve("data/labelled/test_set.csv"), nrows=1).columns
