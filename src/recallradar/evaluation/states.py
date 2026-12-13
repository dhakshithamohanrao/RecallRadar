"""Complaints per US state, for the map of the dashboard. Only totals leave this function.

The state comes from NHTSA field 50, "state of incident", which NHTSA fills since 2026. The owner's own state (field 14) is
never read. The state is not kept next to any complaint: it is read, counted per state, year and component, and dropped.
Groups with fewer than 10 complaints are left out, so that no single complaint can be singled out.
"""
from pathlib import Path

import pandas as pd

from recallradar.ingestion import load_complaints
from recallradar.ingestion.raw_files import read_flat

FIELD = 50
STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"}
ALL = "All components"


def state_counts(raw: Path, complaints: pd.DataFrame, smallest: int = 10) -> pd.DataFrame:
    """state, year, component_group (or "All components"), complaints, severe. `complaints` is the master table."""
    found = read_flat(raw / "FLAT_CMPL.txt", load_complaints.N_FIELDS, {2: "odi_no", FIELD: "state"})
    found = found[found["state"].isin(STATES)].drop_duplicates("odi_no")
    c = complaints[["odi_no", "received_date", "component_group", "crash", "fire", "injured", "deaths"]].merge(found, on="odi_no")
    c = c.assign(year=c["received_date"].dt.year, severe=c["crash"] | c["fire"] | (c["injured"] > 0) | (c["deaths"] > 0))
    parts = [c.assign(component_group=ALL), c]
    out = (pd.concat(parts).groupby(["state", "year", "component_group"]).agg(complaints=("odi_no", "size"), severe=("severe", "sum"))
           .reset_index())
    return out[out["complaints"] >= smallest].astype({"severe": int}).reset_index(drop=True)
