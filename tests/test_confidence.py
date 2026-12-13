"""Pro phase 4: ranking measures, calibration without a look into the future, ranges and sister models."""
import numpy as np
import pandas as pd
import pytest

from recallradar.alerts.confidence import (
    calibrate_for,
    conformal_width,
    ece,
    ndcg_at_k,
    precision_at_k,
    related_warnings,
    sister_models,
    venn_abers,
    walk_forward_calibrate,
)


def test_precision_and_ndcg():
    score, label = np.array([0.9, 0.8, 0.7, 0.1]), np.array([1, 0, 1, 0])
    assert precision_at_k(score, label, 2) == 0.5
    assert ndcg_at_k(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0]), 2) == 1
    assert 0 < ndcg_at_k(score, label, 2) < 1 and ndcg_at_k(-score, np.array([1, 1, 0, 0]), 2) == 0
    assert np.isnan(ndcg_at_k(score, np.zeros(4), 2))


def test_ece_is_zero_for_honest_chances_and_large_for_wrong_ones():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = rng.random(p.size) < p
    assert ece(p, y) < 0.01 and ece(np.full(p.size, 0.9), y) > 0.3


def test_a_year_never_learns_from_its_own_or_the_last_year():
    rng = np.random.default_rng(1)
    year, score = np.repeat(np.arange(2016, 2024), 500), rng.random(4000)
    y = (rng.random(4000) < score).astype(int)
    before = walk_forward_calibrate(score, y, year, "isotonic", first=2016)
    later = y.copy()
    later[year >= 2021] = 1 - later[year >= 2021]          # change what happened in 2021 and later
    after = walk_forward_calibrate(score, later, year, "isotonic", first=2016)
    assert np.allclose(before[year <= 2022], after[year <= 2022])
    assert not np.allclose(before[year == 2023], after[year == 2023])


def test_calibration_of_new_rows_uses_only_older_rows():
    score, y, year = np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 1, 0]), np.array([2016, 2016, 2019, 2019])
    got = calibrate_for(score, y, year, np.array([0.8, 0.8]), np.array([2018, 2021]), "isotonic", first=2016)
    assert got[0] == pytest.approx(0.875) and got[1] == pytest.approx(0.5)      # 2018 knows only 2016; 2021 also 2019


@pytest.mark.parametrize("misses, level, width", [(np.arange(1, 10) / 100, 0.9, 0.09), (np.arange(1, 20) / 100, 0.9, 0.18), (np.array([0.05]), 0.9, 0.05)])
def test_conformal_width(misses, level, width):
    assert conformal_width(misses, level) == pytest.approx(width)


def test_venn_abers_brackets_the_rate():
    rng = np.random.default_rng(2)
    s = rng.random(3000)
    y = (rng.random(3000) < s).astype(int)
    lo, hi = venn_abers(s, y, np.array([0.2, 0.8]))
    assert (lo <= hi).all() and abs(lo[0] - 0.2) < 0.1 and abs(hi[1] - 0.8) < 0.1


def test_sister_models_need_two_shared_recalls_before_the_date():
    r = pd.DataFrame({"campaign_no": ["1", "1", "2", "2", "3", "3"], "make": ["CHEVROLET", "GMC"] * 3, "model": ["SILVERADO", "SIERRA"] * 3,
                      "recall_date": pd.to_datetime(["2015-01-01", "2015-01-01", "2016-01-01", "2016-01-01", "2020-01-01", "2020-01-01"])})
    assert sister_models(r, pd.Timestamp("2017-01-01")) == {(("CHEVROLET", "SILVERADO"), ("GMC", "SIERRA"))}
    assert sister_models(r, pd.Timestamp("2015-06-01")) == set()


def test_related_warnings_only_same_issue_on_sister_models():
    r = pd.DataFrame({"campaign_no": ["1", "1", "2", "2"], "make": ["CHEVROLET", "GMC"] * 2, "model": ["SILVERADO", "SIERRA"] * 2,
                      "recall_date": pd.to_datetime(["2015-01-01"] * 2 + ["2016-01-01"] * 2)})
    a = pd.DataFrame({"alert_id": ["A", "B", "C", "D"], "make": ["CHEVROLET", "GMC", "GMC", "FORD"], "model": ["SILVERADO", "SIERRA", "SIERRA", "F-150"],
                      "issue_id": ["I1", "I1", "I2", "I1"], "alert_date": pd.to_datetime(["2020-03-01", "2020-05-01", "2020-03-01", "2020-03-01"])})
    got = related_warnings(a, r, 6)
    assert set(map(tuple, got.to_numpy())) == {("A", "B"), ("B", "A")}
    assert set(map(tuple, related_warnings(a, r, 6, only_before=True).to_numpy())) == {("B", "A")}
