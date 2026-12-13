"""Pro phase 6: where each warning stands now, and the monthly digest.

Stages of an open warning (raised in the last 12 months):
    New         raised in the newest month of the data
    Rising      more complaints in the last 3 months than in the 3 months before the warning (at least 3 more)
    Calmer      at most half as many
    Steady      in between
    Reviewed / Dismissed   set by you on the warning's page; they win over the others
Older warnings are Closed: whether a recall followed is known by then.
"""
import pandas as pd
import streamlit as st

from app.components.data_access import table

STAGES = ["New", "Rising", "Steady", "Calmer", "Reviewed", "Dismissed", "Closed"]
KEYS = ["issue_id", "make", "model", "year_group"]


def last_month() -> pd.Timestamp:
    return table("series")["month"].max()


@st.cache_data
def recent_counts() -> pd.DataFrame:
    """Complaints of each series in the newest 3 months of the data."""
    s = table("series")
    s = s[s["month"] > last_month() - pd.DateOffset(months=3)]
    return s.groupby(KEYS, as_index=False)["count"].sum().rename(columns={"count": "now_3m"})


def stage_of(a: pd.DataFrame, reviews: pd.DataFrame, newest: pd.Timestamp) -> pd.Series:
    """One stage per warning. `a` has status, alert_month, complaints_3m and now_3m."""
    month = pd.to_datetime(a["alert_month"].astype(str))
    now, then = a["now_3m"].fillna(0), a["complaints_3m"]
    data = pd.Series("Steady", index=a.index)
    data[(now <= then / 2)] = "Calmer"
    data[(now >= then + 3) & (now > then)] = "Rising"
    data[month >= newest] = "New"
    data[a["status"] != "open"] = "Closed"
    by_you = a["alert_id"].map(reviews.set_index("alert_id")["state"].str.capitalize()) if len(reviews) else pd.Series(index=a.index, dtype=object)
    return by_you.where(by_you.notna() & (data != "Closed"), data)


def with_stage(a: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    out = a.merge(recent_counts(), on=KEYS, how="left")
    out["now_3m"] = out["now_3m"].fillna(0).astype(int)
    out["stage"] = stage_of(out, reviews, last_month())
    return out
