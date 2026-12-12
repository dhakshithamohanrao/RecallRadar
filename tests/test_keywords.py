import pandas as pd

from recallradar.nlp.keywords import keyword_groups


def test_keywords_find_the_component_in_the_text():
    t = pd.Series(["The steering wheel locked and the power steering failed", "airbag did not deploy",
                   "nice car", "transmission jerks, then the brake pedal sinks"])
    g = keyword_groups(t)
    assert g[0] == "Steering" and g[1] == "Air bags" and g[2] == "Other"
    assert set(g[3].split("|")) == {"Transmission and driveline", "Brakes"}
