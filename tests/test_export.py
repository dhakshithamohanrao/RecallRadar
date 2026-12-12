import pandas as pd

from recallradar.evaluation.export import SNIPPET, alert_evidence, snippet


def test_snippets_are_short_and_readable():
    s = snippet("THE STEERING LOCKED WHILE DRIVING " * 20, "FORD", "EDGE")
    assert len(s) <= SNIPPET + 4 and s.endswith("...") and not s.isupper()


def test_evidence_only_shows_complaints_received_before_the_alert():
    a = pd.DataFrame({"alert_id": ["A1"], "alert_date": pd.to_datetime(["2022-05-01"]), "issue_id": "i", "make": "X", "model": "Y", "year_group": [2016]})
    c = pd.DataFrame({"issue_id": "i", "make": "X", "model": "Y", "model_year": pd.array([2017] * 3, dtype="Int64"), "odi_no": list("123"),
                      "received_date": pd.to_datetime(["2022-04-30", "2022-05-01", "2020-01-01"]), "is_short": False, "text": "The brakes failed completely while I was driving down a long hill."})
    assert alert_evidence(a, c, 4)["odi_no"].tolist() == ["1"]
