"""Monthly complaint counts per series, by received date, with empty months filled with zero.

A series is one vehicle group (make, model, model-year bin) and one key column: the component
group for the baselines, the issue for the main method.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

VEHICLE = ["make", "model", "year_group"]


@dataclass
class SeriesSet:
    keys: pd.DataFrame        # one row per series
    months: pd.PeriodIndex    # one column per month
    counts: np.ndarray        # complaints, shape (series, months)
    severe: np.ndarray        # complaints with a crash, fire, injury or death
    group: np.ndarray | None = None   # series that share one alert, see alert_months


def year_group(year: pd.Series, size: int) -> pd.Series:
    """First model year of the bin (2018 for 2018-2019). Unknown years become -1."""
    return (year // size * size).fillna(-1).astype(int)


def usable(complaints: pd.DataFrame) -> pd.DataFrame:
    """Complaints that may count towards an alert: no recall notices, copies or empty texts."""
    c = complaints
    return c[~(c["is_recall_notice"] | c["is_duplicate"] | c["is_short"])]


def explode_groups(complaints: pd.DataFrame) -> pd.DataFrame:
    """One row per complaint and component group, so it counts in each component it names."""
    c = complaints.assign(component_group=complaints["component_groups"].str.split("|"))
    return c.explode("component_group", ignore_index=True)


def build_series(complaints: pd.DataFrame, key: str, cfg: dict) -> SeriesSet:
    s = cfg["series"]
    months = pd.period_range(s["first_month"], s["last_month"], freq="M")
    c = complaints.assign(year_group=year_group(complaints["model_year"], s["year_bin"]),
                          month=complaints["received_date"].dt.to_period("M"))
    c = c[c["month"].isin(months)]
    codes = c.groupby([*VEHICLE, key], sort=True).ngroup().to_numpy()
    col = months.get_indexer(c["month"])
    shape = (codes.max() + 1, len(months))
    severe = (c["crash"] | c["fire"] | c["injured"].gt(0) | c["deaths"].gt(0)).to_numpy()
    counts, sev = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
    np.add.at(counts, (codes, col), 1)
    np.add.at(sev, (codes[severe], col[severe]), 1)
    keys = c.assign(_s=codes).drop_duplicates("_s").sort_values("_s")[[*VEHICLE, key]]
    return SeriesSet(keys.reset_index(drop=True), months, counts, sev)
