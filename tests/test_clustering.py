import numpy as np
import pandas as pd

from recallradar.clustering.assign_new import assign
from recallradar.clustering.label_clusters import keywords
from recallradar.nlp.issue_text import issue_text


def test_issue_text_keeps_only_the_failure():
    t = ("The contact owns a 2019 Ram 1500. The contact stated that the steering locked at 60 MPH. The vehicle was "
         "not repaired. The manufacturer was notified of the failure. The failure mileage was 12,000.")
    assert issue_text(t, "RAM", "1500") == "the steering locked at 60 MPH"


def test_issue_text_drops_the_brand_but_never_becomes_empty():
    assert "JEEP" not in issue_text("MY JEEP CHEROKEE ROLLED AWAY WHILE IN PARK", "JEEP", "CHEROKEE")
    assert issue_text("The contact owns a 2012 Ford.", "FORD", "EDGE") == "The contact owns a 2012 Ford."


def test_assignment_respects_component_and_threshold():
    issues = pd.DataFrame({"issue_id": ["a", "b"], "component_group": ["Steering", "Brakes"]})
    c = pd.DataFrame({"odi_no": ["1", "2", "3", "4"], "component_groups": ["Steering", "Steering", "Other", "Brakes"]})
    v = np.array([[1, 0], [0, 1], [0, 1], [0.7, 0.7]], dtype=np.float32)
    out = assign(c, v, issues, np.eye(2, dtype=np.float32), 0.9)
    # 2 looks like the brakes issue but only names steering; 4 is not similar enough.
    assert out["issue_id"].tolist() == ["a", "unassigned", "b", "unassigned"]


def test_keywords_separate_issues():
    t = pd.Series(["shifter cable bushing broke"] * 3 + ["oil leak and smoke"] * 3)
    k = keywords(t, pd.Series(["x"] * 3 + ["y"] * 3), top=4)
    assert "bushing" in k["x"] and "smoke" in k["y"] and "bushing" not in k["y"]
