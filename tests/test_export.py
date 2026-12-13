import pandas as pd

from recallradar.evaluation.export import (
    SNIPPET,
    WEB,
    alert_evidence,
    defect,
    publishable,
    snippet,
    typical_words,
)
from recallradar.evaluation.lead_time import earlier_step
from recallradar.utils.paths import resolve


def test_snippets_are_short_and_readable():
    s = snippet("THE STEERING LOCKED WHILE DRIVING " * 20)
    assert len(s) <= SNIPPET + 4 and s.endswith("...") and not s.isupper()


def test_evidence_only_shows_complaints_received_before_the_alert():
    a = pd.DataFrame({"alert_id": ["A1"], "alert_date": pd.to_datetime(["2022-05-01"]), "issue_id": "i", "make": "X", "model": "Y", "year_group": [2016]})
    c = pd.DataFrame({"issue_id": "i", "make": "X", "model": "Y", "model_year": pd.array([2017] * 3, dtype="Int64"), "odi_no": list("123"),
                      "received_date": pd.to_datetime(["2022-04-30", "2022-05-01", "2020-01-01"]), "is_short": False, "text": "The brakes failed completely while I was driving down a long hill."})
    assert alert_evidence(a, c, 4)["odi_no"].tolist() == ["1"]


def test_defect_text_starts_with_the_failure():
    text = "Ford Motor Company (Ford) is recalling certain 2020-2021 Explorer vehicles with 2.3L engines. The axle bolt may break."
    assert defect(text, 300) == "The axle bolt may break."
    assert defect("A short text without the usual sentence.", 300).startswith("A short")


def test_earlier_step_ignores_later_and_old_events():
    a = pd.DataFrame({"alert_id": ["A1", "A2"], "series_id": [1, 2], "alert_date": pd.to_datetime(["2022-05-01"] * 2)})
    e = pd.DataFrame({"series_id": [1, 1, 2, 2], "event_date": pd.to_datetime(["2022-04-20", "2022-06-01", "2022-06-01", "2020-01-01"])})
    got = earlier_step(a, e)
    assert got[0] == pd.Timestamp("2022-04-20") and pd.isna(got[1])


def test_addresses_are_masked_but_distances_stay():
    s = snippet("I parked at 8761 Ferry St in Montague, MI 49437 when the brakes failed.")
    assert "8761" not in s and "49437" not in s and "the brakes failed" in s
    for keep in ("We drove 60 MILES ON THE ROAD before the 2021 Ford Edge ST stalled.", "It happened at 45 MPH ON HIGHWAY 10, after 12000 miles."):
        assert snippet(keep) == keep


def test_web_addresses_are_hidden():
    assert publishable("See https://www.jane-miller.com/car?id=3 for photos of the broken axle.") == "See [link] for photos of the broken axle."
    assert "miller" not in publishable("The steering got stiff, more at janemiller.com and it locks up.")
    assert publishable("It stalls at 2.5 miles.The dealer said no.") == "It stalls at 2.5 miles.The dealer said no."
    assert snippet("SEE HTTP://A.COM/B THE AXLE BROKE WHILE DRIVING.") == "See [link] the axle broke while driving."
    assert typical_words("stiff, turning, janemiller com, https, steering feels") == "stiff, turning, steering feels"


def test_published_files_hold_no_web_address_of_an_owner():
    folder = resolve("data/artifacts")
    for name, column in (("examples", "snippet"), ("ai_quotes", "quote")):
        assert not pd.read_parquet(folder / f"{name}.parquet")[column].str.contains(WEB.pattern, case=False, regex=True).any()
    for name in ("alerts", "issues", "smarter_new_issues"):
        words = pd.read_parquet(folder / f"{name}.parquet")["keywords"]
        assert (words == words.map(typical_words)).all() and words.str.len().gt(0).all()
