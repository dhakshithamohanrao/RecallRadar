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
