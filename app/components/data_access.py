"""Cached readers for data/artifacts. The app never computes models; it only reads these files."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "data" / "artifacts"
YEAR_BIN = 4
SHORT_NAMES = {"KIA": "Kia", "RAM": "Ram", "RIO": "Rio", "FIT": "Fit"}
# Phrases of the NHTSA call centre ("the contact owns a ...") say nothing about the failure.
FILLER = {"owns", "diagnosed", "repaired", "notified", "approximate", "approximately", "taken", "informed", "recurred", "indicated",
          "undisclosed", "regards", "came", "able", "didn", "consumer writes"}


@st.cache_resource
def _loaded() -> dict:
    return {"version": None}


def reload_if_changed() -> None:
    """Forget cached tables when the files change, for example after an update of the live app."""
    version, seen = max(p.stat().st_mtime_ns for p in ARTIFACTS.iterdir()), _loaded()
    if seen["version"] != version:
        st.cache_data.clear()
        seen["version"] = version


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / f"{name}.parquet")


@st.cache_data
def meta() -> dict:
    return json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))


def title_case(text: str) -> str:
    """FORD -> Ford, but BMW, GMC, F-150, CR-V and ID.4 stay as they are."""
    def word(w: str) -> str:
        if w in SHORT_NAMES:
            return SHORT_NAMES[w]
        if any(ch.isdigit() for ch in w):
            return w
        return "-".join(p if len(p) <= 3 else p.capitalize() for p in w.split("-"))
    return " ".join(word(w) for w in text.split())


def clean_keywords(words: str) -> str:
    parts = words.split(", ")
    return ", ".join([p for p in parts if p not in FILLER] or parts)


def year_label(year: int) -> str:
    return f"{year}-{year + YEAR_BIN - 1}" if year > 0 else "unknown"


@st.cache_data
def alerts() -> pd.DataFrame:
    a = table("alerts").copy()
    a["keywords"] = a["keywords"].map(clean_keywords)
    a["years"] = a["year_group"].map(year_label)
    a["vehicle"] = a["make"].map(title_case) + " " + a["model"].map(title_case) + " " + a["years"]
    a["issue"] = a["keywords"].str.split(", ").str[:4].str.join(", ")
    a["known"] = a["earlier_step"].notna()
    return a


@st.cache_data
def hit_rates() -> dict[bool, float]:
    """Share of confirmed warnings in the test period, by whether an official step already existed."""
    start, end = meta()["test_period"]
    t = alerts()
    t = t[t["alert_date"].between(start, end)]
    return t["status"].eq("confirmed").groupby(t["known"]).mean().to_dict()


@st.cache_data
def monthly(make: str, model: str, year_group: int, issue_id: str) -> pd.DataFrame:
    """Every full month of one series, with zeros where nobody complained."""
    s = table("series")
    s = s[(s["make"] == make) & (s["model"] == model) & (s["year_group"] == year_group) & (s["issue_id"] == issue_id)]
    last = pd.Timestamp(meta()["last_complaint"]).to_period("M") - 1
    months = pd.period_range("2013-01", last, freq="M").to_timestamp()
    out = s.set_index("month")[["count", "severe_count"]].reindex(months, fill_value=0)
    out["expected"] = out["count"].rolling(12).mean().shift(1)
    return out.rename_axis("month").reset_index()


@st.cache_data
def vehicle_events(make: str, model: str, year_group: int, component: str) -> pd.DataFrame:
    """Recalls and investigations on the same vehicle and component."""
    e = table("events")
    e = e[(e["make"] == make) & (e["model"] == model)]
    e = e[(e["year_from"].fillna(0) <= year_group + YEAR_BIN - 1) & (e["year_to"].fillna(9999) >= year_group)]
    same = e["component_groups"].map(lambda groups: component in groups.split("|")).astype(bool)
    return e[same].sort_values("event_date")
