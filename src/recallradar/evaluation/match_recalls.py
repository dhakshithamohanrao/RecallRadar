"""Which series does an event (recall or investigation) belong to?

Rule-based matching: same make, same model family, overlapping model years and a shared
component group. Phase 8 adds the meaning of the recall text.
"""
import numpy as np
import pandas as pd


def match_events(events: pd.DataFrame, keys: pd.DataFrame, event_id: str, date: str,
                 year_bin: int, key: str = "component_group") -> pd.DataFrame:
    """Pairs of event and series: event_id, event_date, series_id."""
    ev = events[[event_id, date, "make", "model", "year_from", "year_to", "component_groups"]]
    ev = ev.assign(**{key: ev["component_groups"].str.split("|")}).explode(key)
    ev = ev[ev[key] != "Other"]
    pairs = ev.merge(keys.assign(series_id=np.arange(len(keys))), on=["make", "model", key])
    lo = pairs["year_from"].fillna(0).astype(int)        # no year given = every year
    hi = pairs["year_to"].fillna(9999).astype(int)
    overlap = (pairs["year_group"] <= hi) & (pairs["year_group"] + year_bin - 1 >= lo)
    out = pairs.loc[overlap & (pairs["year_group"] > 0), [event_id, date, "series_id"]]
    out.columns = ["event_id", "event_date", "series_id"]
    return out.drop_duplicates().reset_index(drop=True)
