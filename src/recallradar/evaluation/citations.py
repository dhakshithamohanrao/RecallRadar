"""Ground truth at the level of the failure: complaints that name a recall number.

A recall notice describes the cause ("camshaft lobe may shear off"), an owner the symptom ("hard
brake pedal"), so their texts are hard to match by meaning. But tens of thousands of complaints
describe a failure AND cite the recall for it. They tell which issue a recall was about.

These links are used ONLY to grade alerts. They come from complaints filed after the recall and
must never reach a detector.
"""
import pandas as pd

_NUMBER = r"\b(\d{2})[ -]?([VE])[ -]?(\d{3})(?:000)?\b"
_RECALL_TALK = r"\brecall|\bparts?\b[^.]{0,40}\b(?:not (?:yet )?available|unavailable)|\bremedy\b"


def citing_complaints(complaints: pd.DataFrame, assigned: pd.DataFrame, campaigns: set) -> pd.DataFrame:
    """odi_no, campaign_no, issue_id for complaints that describe a failure and name a recall."""
    c = complaints[complaints["mentions_campaign"] & ~complaints["is_recall_notice"] & ~complaints["is_duplicate"]
                   & ~complaints["is_short"]]
    found = c["text"].str.upper().str.findall(_NUMBER)
    out = c[["odi_no", "received_date"]].assign(campaign_no=found).explode("campaign_no").dropna()
    out["campaign_no"] = out["campaign_no"].map(lambda t: "".join(t) + "000")
    out = out[out["campaign_no"].isin(campaigns)].drop_duplicates(["odi_no", "campaign_no"])
    out["issue_id"] = out["odi_no"].map(assigned.set_index("odi_no")["issue_id"])
    return out[out["issue_id"].notna() & out["issue_id"].ne("unassigned")]


def recall_talk_share(complaints: pd.DataFrame, assigned: pd.DataFrame) -> pd.Series:
    """Per issue, the share of its complaints that talk about a recall or missing parts."""
    talk = complaints.set_index("odi_no")["text"].str.contains(_RECALL_TALK, case=False, regex=True)
    a = assigned[assigned["issue_id"] != "unassigned"]
    return a["odi_no"].map(talk).groupby(a["issue_id"].to_numpy()).mean()


def recall_issues(citing: pd.DataFrame, issue_component: pd.Series, recalls: pd.DataFrame,
                  min_citing: int = 3, min_share: float = 0.10) -> pd.DataFrame:
    """Links campaign_no, issue_id, citing. An issue belongs to a recall when at least `min_share`
    of its citing complaints (and two of them) fall into it and the component agrees."""
    groups = recalls.groupby("campaign_no")["component_groups"].agg(lambda s: set("|".join(s).split("|")))
    n = citing.groupby(["campaign_no", "issue_id"]).size().rename("citing").reset_index()
    total = n.groupby("campaign_no")["citing"].transform("sum")
    same = [issue_component.get(i) in groups.get(c, set()) for c, i in zip(n["campaign_no"], n["issue_id"])]
    keep = (total >= min_citing) & (n["citing"] >= 2) & (n["citing"] >= min_share * total) & pd.Series(same, index=n.index)
    return n[keep].reset_index(drop=True)
