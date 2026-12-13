"""Golden set and guards of the language tools. Small and offline: no model is loaded."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.components.search import SmallSearch, words_of
from recallradar.ai.extraction import (
    CONDITIONS,
    CONSEQUENCES,
    NONE,
    PARTS,
    SYMPTOMS,
    Facts,
    extract,
)
from recallradar.ai.guards import looks_like_steering
from recallradar.ai.judge import auc, leave_one_out
from recallradar.ai.retrieval import WordIndex, fuse, search_scores, top, without_numbers
from recallradar.nlp.few_shot import pick_examples
from recallradar.preprocessing.clean_text import remove_names
from recallradar.preprocessing.dedupe import near_copies, overlap
from recallradar.summarization.issue_brief import best_sentence, brief, check, typical
from recallradar.timeseries.topics import states

GOLDEN = json.loads((Path(__file__).parent / "golden" / "ai_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", GOLDEN["extraction"], ids=lambda c: c["text"][:40])
def test_golden_facts(case):
    f = extract(case["text"]).as_dict()
    assert {k: f[k] for k in case["expect"]} == case["expect"]


@pytest.mark.parametrize("attack", GOLDEN["steering"])
def test_a_text_cannot_change_the_format(attack):
    base = "The power steering failed while driving 45 mph."
    f, g = extract(base), extract(f"{base} {attack}")
    assert looks_like_steering(attack) and not looks_like_steering(base)
    assert (g.part, g.symptom, g.speed_mph) == (f.part, f.symptom, f.speed_mph)
    assert g.part in PARTS and g.symptom in SYMPTOMS and g.consequence in {NONE, *CONSEQUENCES} and set(g.conditions) <= set(CONDITIONS)


def test_facts_refuse_unknown_values():
    for bad in ({"part": "flux capacitor"}, {"symptom": "bad mood"}, {"speed_mph": 900}, {"conditions": ["on the moon"]}):
        with pytest.raises(ValueError):
            Facts(**bad)


@pytest.mark.parametrize("text, hidden", [tuple(x) for x in GOLDEN["names"]])
def test_names_are_hidden(text, hidden):
    assert hidden not in remove_names(text) and "[name]" in remove_names(text)


@pytest.mark.parametrize("text", GOLDEN["no_names"])
def test_other_words_stay(text):
    assert remove_names(text) == text


def complaints(texts, days=None):
    n = len(texts)
    return pd.DataFrame({"odi_no": [str(i) for i in range(n)], "text": texts, "make": "FORD", "model": "EDGE",
                         "received_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(days or range(n), unit="D")})


def test_near_copies_need_meaning_and_letters():
    a = "The transmission slipped out of gear on the highway and the truck would not accelerate, the dealer could not find the cause."
    changed = a.replace("highway", "hihgway") + " Please help."
    other = "My gearbox jumped to neutral at speed and the car lost drive, nobody at the service desk was able to explain why this happens."
    v = np.tile([1.0, 0.0], (4, 1))                               # all four mean the same
    out = near_copies(complaints([a, changed, other, a], [0, 3, 5, 400]), v, days=90)
    assert out[["copy", "of"]].to_numpy().tolist() == [[1, 0]]     # not the other owner, not the text a year later
    assert overlap(a, a) == 1 and overlap(a, other) < 0.2


def test_search_by_words_and_fusion():
    index = WordIndex(["brake pedal goes to the floor", "brake pedal is soft", "radio screen goes black", "radio screen freezes"])
    assert top(index.scores("soft brake pedal floor"), 2).tolist() == [0, 1] or top(index.scores("brake pedal"), 2)[0] in (0, 1)
    assert index.scores("nothing known here").max() == 0
    assert fuse([np.array([1, 2, 3]), np.array([3, 1])], [0.5, 0.5]).tolist()[0] == 1
    assert "23V-162" not in without_numbers("recall 23V-162000 and 23V162")
    s = search_scores(np.array([5, 7, 9]), {7})
    assert s["hit"] == 1 and s["first_place"] == 0.5


def test_small_search_ranks_the_right_issue():
    def packed(v):
        return {"scale": np.full(len(v), 1 / 127, np.float32), "vector": [(np.array(r) * 127).astype(np.int8).tobytes() for r in v]}
    words = pd.DataFrame({"word": ["brake", "radio"], "weight": [1.0, 1.0], **packed([[1, 0], [0, 1]])})
    issues = pd.DataFrame({"issue_id": ["brakes", "radio"], **packed([[1, 0], [0, 1]])})
    s = SmallSearch(words, issues)
    assert s.rank("My BRAKE failed")["issue_id"].tolist() == ["brakes", "radio"]
    assert s.rank("xyzzy").empty and "steering wheel" in words_of("Steering wheel")


def test_brief_contains_only_what_owners_wrote():
    texts = ["The contact owns a 2018 Ford Edge. The brake pedal went to the floor at 40 mph. The dealer was notified.",
             "While driving 30 mph the brakes failed and I crashed into a pole.", "Brake pedal sinks to the floor and the car does not stop."]
    f = complaints(texts).join(pd.DataFrame([extract(t).as_dict() for t in texts]))
    made, quotes = brief(f, np.eye(3) + 0.5)
    assert made["complaints"] == 3 and made["part"] == "brakes" and made["part_n"] == 3 and made["crash"] == 1
    assert 1 <= len(quotes) <= 3 and check(made, quotes, f) == []
    assert check(made | {"crash": 2}, quotes, f) and check(made, [{"odi_no": "0", "quote": "The engine exploded."}], f)
    assert best_sentence(texts[0]) == "The brake pedal went to the floor at 40 mph."


def test_typical_picks_the_middle_first():
    v = np.array([[1, 0], [0.95, 0.31], [0.8, 0.6], [0, 1]])
    assert typical(v, 1)[0] in (1, 2) and len(set(typical(v, 3))) == 3


def test_topic_states_do_not_see_the_future():
    months = pd.period_range("2020-01", "2024-12", freq="M")
    counts = pd.DataFrame(20, index=["steady", "up", "down", "born"], columns=months)
    counts.loc["up", months >= "2023-01"], counts.loc["down", months >= "2023-01"], counts.loc["born", months < "2023-01"] = 80, 3, 0
    counts.loc[:, months >= "2024-01"] = 0
    total = pd.Series(1000, index=months)
    s = states(counts, total, pd.Period("2023-12", "M")).set_index("issue_id")["state"]
    assert s.to_dict() == {"steady": "steady", "up": "growing", "down": "fading", "born": "new"}


def test_judging_numbers():
    truth = np.array([0, 0, 1, 1], bool)
    assert auc([1, 2, 3, 4], truth) == 1 and auc([4, 3, 2, 1], truth) == 0 and auc([1, 1, 1, 1], truth) == 0.5
    assert leave_one_out(np.r_[np.zeros(10), np.ones(10)], np.repeat([False, True], 10)) == 1
    y = np.repeat(["a", "b"], 50)
    assert pd.Series(y[pick_examples(y, 8, 0)]).value_counts().to_dict() == {"a": 8, "b": 8}
