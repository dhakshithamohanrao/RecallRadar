"""Every page must open without an error and carry the disclaimer."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.components.data_access import title_case

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["app/Home.py", *sorted(f"app/pages/{p.name}" for p in (ROOT / "app/pages").glob("*.py"))]


def open_page(page: str) -> AppTest:
    return AppTest.from_file(str(ROOT / page), default_timeout=60).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_with_disclaimer(page):
    at = open_page(page)
    assert not at.exception
    assert any("not safety findings" in c.value for c in at.caption)


def test_filters_without_a_match_show_a_message():
    at = open_page("app/pages/1_Warnings.py")
    at.selectbox[0].select("PONTIAC").run()
    assert not at.exception and "No warning fits" in at.info[0].value


def test_unknown_warning_in_the_link_falls_back():
    at = AppTest.from_file(str(ROOT / "app/pages/2_Issue_Detail.py"), default_timeout=60)
    at.query_params["alert"] = "does-not-exist"
    assert not at.run().exception


@pytest.mark.parametrize("raw, nice", [("FORD", "Ford"), ("BMW", "BMW"), ("MERCEDES-BENZ", "Mercedes-Benz"), ("KIA", "Kia"),
                                       ("F-150", "F-150"), ("CR-V", "CR-V"), ("GRAND CHEROKEE", "Grand Cherokee")])
def test_vehicle_names(raw, nice):
    assert title_case(raw) == nice


def test_vehicle_without_any_recall_is_no_error():
    from app.components.data_access import vehicle_events
    assert vehicle_events("FORD", "NO SUCH MODEL", 2020, "Brakes").empty


def test_search_finds_a_sensible_issue():
    at = open_page("app/pages/3_Describe_a_Problem.py")
    at.text_input[0].set_value("power steering fails and the wheel is hard to turn").run()
    assert not at.exception and any("steering" in m.value.lower() for m in at.markdown[1:3])
    at.text_input[0].set_value("qwrtz").run()
    assert not at.exception and "None of these words" in at.info[0].value


def test_brief_is_shown_with_its_warning():
    from app.components.language import brief_lines, quotes
    at = open_page("app/pages/2_Issue_Detail.py")
    chosen = at.selectbox[0].value
    assert not brief_lines(chosen) or "In short" in [s.value for s in at.subheader]
    assert len(quotes(chosen)) <= 3 and brief_lines("no-such-warning") == []



def test_every_warning_has_a_chance_with_a_range():
    from app.components.confidence import chances, related
    from app.components.data_access import table
    c = chances()
    assert not open_page("app/pages/1_Warnings.py").exception
    assert set(table("alerts")["alert_id"]) == set(c["alert_id"])
    assert ((c["range_low"] <= c["chance"]) & (c["chance"] <= c["range_high"]) & c["chance"].between(0, 1)).all()
    assert related("no-such-warning").empty


def test_issue_page_shows_the_chance():
    from app.components.confidence import chances, related
    ids = chances()["alert_id"]
    with_sister = next(i for i in ids if not related(i).empty)
    for chosen in (with_sister, ids.iat[0]):
        at = AppTest.from_file(str(ROOT / "app/pages/2_Issue_Detail.py"), default_timeout=60)
        at.session_state["alert_id"] = chosen
        at.run()
        assert not at.exception and any(m.label == "Chance" for m in at.metric)


def test_about_page_explains_the_monthly_update():
    from app.components.monitoring import RESULT, checks, refresh_text
    at = open_page("app/pages/6_About_Data.py")
    assert not at.exception and any("Data checks" in m.value for m in at.markdown)
    assert "not run yet" in refresh_text(None)
    info = {"finished": "2027-01-15T06:40:00+00:00", "where": "GitHub Actions", "last_complaint": "2027-01-12",
            "new_complaints": {"complaints_read": 6123}, "total_minutes": 31.4}
    assert "6,123 new complaints" in refresh_text(info) and "2027-01-15" in refresh_text(info)
    assert checks()["Result"].isin(RESULT.values()).all()
