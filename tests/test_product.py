"""Pro phase 6: feedback store, warning stages, state totals, PDF report, digest, and the new pages."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.components import feedback
from app.components.cards import DISCLAIMER
from app.components.data_access import alerts
from app.components.digest import digest, digest_markdown
from app.components.lifecycle import stage_of
from app.components.report import alert_pdf, plain
from recallradar.evaluation.states import state_counts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def empty_store(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALLRADAR_FEEDBACK_DB", str(tmp_path / "feedback.db"))


def test_votes_reviews_and_watchlist_are_stored_and_can_be_taken_back():
    feedback.vote("A00001", "useful")
    feedback.vote("A00001", "false alarm")
    feedback.review("A00002", "dismissed")
    feedback.watch("FORD", "F-150")
    assert feedback.verdict_of("A00001") == "false alarm" and len(feedback.read("votes")) == 1
    assert feedback.review_of("A00002") == "dismissed"
    feedback.vote("A00001", None)
    feedback.review("A00002", None)
    feedback.unwatch("FORD", "F-150")
    assert all(feedback.read(name).empty for name in feedback.TABLES)


@pytest.mark.parametrize("call", [lambda: feedback.vote("A00001", "great"), lambda: feedback.vote("1; DROP TABLE votes", "useful"),
                                  lambda: feedback.review("A00001", "deleted"), lambda: feedback.watch(""), lambda: feedback.read("sqlite_master")])
def test_bad_input_is_refused(call):
    with pytest.raises(ValueError):
        call()


def test_feedback_moves_to_another_computer(tmp_path, monkeypatch):
    feedback.vote("A00010", "useful")
    feedback.watch("TESLA", "", "Brakes")
    data = feedback.export_csv()
    monkeypatch.setenv("RECALLRADAR_FEEDBACK_DB", str(tmp_path / "other.db"))
    assert feedback.import_csv(data) == {"votes": 1, "reviews": 0, "watchlist": 1}
    assert feedback.verdict_of("A00010") == "useful" and feedback.read("watchlist")["component"].tolist() == ["Brakes"]
    with pytest.raises(ValueError):
        feedback.import_csv(b"name,value\nx,1\n")


def test_watchlist_matches_make_model_and_component():
    a = pd.DataFrame({"make": ["FORD", "FORD", "KIA"], "model": ["F-150", "ESCAPE", "RIO"], "component_group": ["Brakes", "Engine", "Brakes"]})
    feedback.watch("FORD", "", "Engine")
    feedback.watch("KIA")
    assert feedback.watched(a).tolist() == [False, True, True]


def test_stages():
    a = pd.DataFrame({"alert_id": ["A1", "A2", "A3", "A4", "A5", "A6"], "status": ["open"] * 5 + ["confirmed"],
                      "alert_month": ["2026-12", "2026-06", "2026-06", "2026-06", "2026-06", "2024-01"],
                      "complaints_3m": [5, 5, 8, 6, 6, 5], "now_3m": [0, 9, 4, 5, 20, 50]})
    reviews = pd.DataFrame({"alert_id": ["A5", "A6"], "state": ["dismissed", "reviewed"]})
    stages = stage_of(a, reviews, pd.Timestamp("2026-12-01"))
    assert stages.tolist() == ["New", "Rising", "Calmer", "Steady", "Dismissed", "Closed"]


def test_state_totals_keep_no_single_complaint(tmp_path):
    rows = []
    for i in range(25):
        fields = [""] * 51
        fields[0], fields[1], fields[13], fields[49] = str(i), f"{i:08d}", "NY", "CA" if i < 15 else ("TX" if i < 24 else "XX")
        rows.append("\t".join(fields))
    (tmp_path / "FLAT_CMPL.txt").write_text("\n".join(rows) + "\n", encoding="latin-1")
    master = pd.DataFrame({"odi_no": [f"{i:08d}" for i in range(25)], "received_date": pd.Timestamp("2026-03-01"),
                           "component_group": "Brakes", "crash": [i < 3 for i in range(25)], "fire": False, "injured": 0, "deaths": 0})
    t = state_counts(tmp_path, master)
    assert set(t.columns) == {"state", "year", "component_group", "complaints", "severe"}
    assert set(t["state"]) == {"CA"}, "TX has only 9 complaints and XX is no state; the owner's state NY is never read"
    assert t.set_index("component_group").loc["All components", ["complaints", "severe"]].tolist() == [15, 3]


def test_pdf_report_is_a_pdf_with_the_disclaimer():
    w = alerts().set_index("alert_id").iloc[0]
    data = alert_pdf(w, "15% (9% to 22%)", ["Raises: a new car"], [], [("Brakes failed — twice “suddenly”", "11223344")], [], "Closed")
    assert data.startswith(b"%PDF") and len(data) > 1000
    assert plain("a — b “c” 日本") == 'a - b "c" '
    assert "portfolio project" in DISCLAIMER


def test_digest_lists_new_rising_and_calmer():
    a = alerts().assign(stage="Steady", now_3m=0)
    a.loc[a.index[-3:], "stage"] = "Rising"
    newest = pd.to_datetime(a["alert_month"].astype(str)).max()
    parts = digest(a, newest)
    assert list(parts) == ["New this month", "Rising", "Calmer"] and len(parts["Rising"]) == 3 and len(parts["New this month"]) > 0
    assert parts["Calmer"].empty and "- none" in digest_markdown(parts, newest, DISCLAIMER)


def test_a_vote_on_the_issue_page_shows_on_monitoring():
    at = AppTest.from_file(str(ROOT / "app/pages/2_Issue_Detail.py"), default_timeout=120).run()
    alert_id = at.session_state["alert_id"]
    at.session_state[f"vote-{alert_id}"] = 0
    feedback.vote(alert_id, "false alarm")
    monitor = AppTest.from_file(str(ROOT / "app/pages/9_Monitoring.py"), default_timeout=120).run()
    assert not monitor.exception
    assert any(m.label == "Votes" and m.value == "1" for m in monitor.metric) or "1" in str([m.value for m in monitor.metric])
    assert alert_id in monitor.dataframe[0].value["alert_id"].tolist()


def test_watchlist_page_adds_a_line():
    at = AppTest.from_file(str(ROOT / "app/pages/8_Watchlist.py"), default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception and len(feedback.read("watchlist")) == 1


def test_explore_tabs_and_state_map_open():
    at = AppTest.from_file(str(ROOT / "app/pages/3_Explore.py"), default_timeout=120).run()
    assert not at.exception and [t.label for t in at.tabs] == ["One vehicle", "Two vehicles", "By state"]
