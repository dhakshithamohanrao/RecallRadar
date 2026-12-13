"""Parts of the dashboard that come from the language tools: briefs, the state of a problem and the small search."""
import pandas as pd
import streamlit as st

from app.components.data_access import clean_keywords, table
from app.components.search import SmallSearch

STATES = {"new": ("New", "violet", ":material/fiber_new:", "hardly any complaints in the two years before"),
          "growing": ("Growing", "orange", ":material/trending_up:", "a clearly larger share of all complaints than in the two years before"),
          "steady": ("Steady", "gray", ":material/trending_flat:", "about the same share of all complaints as in the two years before"),
          "fading": ("Fading", "blue", ":material/trending_down:", "a clearly smaller share of all complaints than in the two years before"),
          "quiet": ("Quiet", "gray", ":material/bedtime:", "very few complaints")}


@st.cache_resource
def _engine(version: int) -> SmallSearch:
    return SmallSearch(table("ai_words"), table("ai_issues"))


def find_issues(text: str, n: int = 10) -> pd.DataFrame:
    """The issues closest to a description, with their component and state."""
    found = _engine(len(table("ai_words"))).rank(text).head(n)
    t = found.merge(table("issues"), on="issue_id").merge(table("ai_topics")[["issue_id", "state", "last_12m"]], on="issue_id", how="left")
    t["keywords"] = t["keywords"].map(clean_keywords)
    return t


def state_badge(state: str) -> None:
    label, color, icon, meaning = STATES[state]
    st.badge(label, color=color, icon=icon, help=f"On all cars, in the last 12 months: {meaning}")


def brief_lines(alert_id: str) -> list[str]:
    """Counted facts of one warning as short sentences."""
    b = table("ai_briefs").set_index("alert_id")
    if alert_id not in b.index:
        return []
    w = b.loc[alert_id]
    n, lines = int(w["complaints"]), []
    if w["part_n"] >= 2:
        lines.append(f"Part named most: **{w['part']}** ({int(w['part_n'])} of {n} complaints)")
    if w["symptom_n"] >= 2:
        lines.append(f"What happens most: **{w['symptom']}** ({int(w['symptom_n'])} of {n})")
    if w["speed_n"] >= 3:
        lines.append(f"Speeds named by {int(w['speed_n'])} owners, middle value **{w['speed_median']:.0f} mph**")
    if w["condition"] != "none" and w["condition_n"] >= 2:
        lines.append(f"Situation named most: **{w['condition']}** ({int(w['condition_n'])} of {n})")
    events = [f"{int(w[k])} {name}" for k, name in (("injury", "with an injury"), ("crash", "with a crash"), ("fire", "with a fire"),
                                                  ("near_crash", "nearly a crash"), ("stranded", "towed or stranded")) if w[k]]
    if events:
        lines.append("According to the owners: " + ", ".join(events))
    return lines


def quotes(alert_id: str) -> pd.DataFrame:
    q = table("ai_quotes")
    q = q[q["alert_id"] == alert_id]
    return q.assign(quote=[t.capitalize() if t.isupper() else t for t in q["quote"]])


def comparison() -> pd.DataFrame:
    """Every language tool against a simple method, both measured after 2021 or on hand labels."""
    s = table("ai_search")
    s = s[s["period"] == "2022 and later"].set_index("method")["hit"]
    light = table("ai_light")
    light = light[light["question"] == "recall description"].set_index("method")["in_first_10"]
    j = table("ai_judges")
    j = j[j["test"] == "hand-checked pairs"].set_index("method")["auc"]
    e = table("ai_extraction").set_index(["field", "method"])["test"]
    f = table("ai_full_training").set_index("model")["macro_f1"]
    c, b = table("ai_copies_planted"), table("ai_briefs_check").iloc[0]
    c = c[c["change"] != "other case and commas"]
    rows = [("Find complaints about a recall", "Plain word search", s["Words (BM25)"], "Words, meaning and a small reader model", s["Words + meaning + careful reader"], "right one in the first 10"),
            ("Find the right issue (this dashboard)", "Plain word search", light["Words (BM25)"], "Small search by meaning", light["Small search of the dashboard"], "right one in the first 10"),
            ("Recognise the symptom", "Most frequent answer", e["symptom", "Most frequent answer"], "Word rules", e["symptom", "Word rules"], "right answers"),
            ("Recognise the part", "Most frequent answer", e["part", "Most frequent answer"], "Word rules", e["part", "Word rules"], "right answers"),
            ("Name the component", "Word counts", f["TF-IDF + logistic regression"], "Fine-tuned small model", f["Fine-tuned small model"], "macro F1"),
            ("Find changed copies", "Equal text only", c["exact_rule"].mean(), "Meaning and letters", c["near_copies"].mean(), "copies found"),
            ("Choose typical complaints", "The newest ones", b["newest"], "The typical ones", b["typical"], "closeness to later complaints"),
            ("Match a recall to an issue", "Similar meaning", j["Similar meaning"], "Small reader model", j["Careful reader"], "AUC, 0.5 is guessing")]
    t = pd.DataFrame(rows, columns=["Task", "Simple method", "Simple", "Language tool", "Tool", "Measured as"])
    t["Simple"], t["Tool"] = 100 * t["Simple"], 100 * t["Tool"]
    return t
