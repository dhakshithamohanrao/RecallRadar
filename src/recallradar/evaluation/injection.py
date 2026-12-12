"""Plant artificial defects in the complaint counts and see whether a method finds them.

Real recalls cannot tell whether a detector missed a growing problem or whether there was nothing to
see. A planted defect has a known start and size.
"""
import numpy as np
import pandas as pd

from recallradar.timeseries.build_series import VEHICLE, SeriesSet
from recallradar.timeseries.detectors import rolling_sum


def choose_sites(series: SeriesSet, vehicle: SeriesSet, official: SeriesSet, first: str, last: str,
                 rng: np.random.Generator, max_before: int = 2, min_vehicle: int = 12) -> pd.DataFrame:
    """One quiet issue per start month, on a vehicle people do complain about, so that the planted
    defect is the only thing that happens there."""
    key = [*VEHICLE, "component_group"]
    site = series.keys.assign(series_id=np.arange(len(series.keys)))
    site = site.merge(official.keys[key].assign(official_id=np.arange(len(official.keys))), on=key)
    site = site.merge(vehicle.keys[VEHICLE].assign(vehicle_id=np.arange(len(vehicle.keys))), on=VEHICLE)
    site = site[site["year_group"] > 0]
    before, around = rolling_sum(series.counts, 12), rolling_sum(vehicle.counts, 12)
    rows, used = [], set()
    for start in range(series.months.get_loc(pd.Period(first, "M")), series.months.get_loc(pd.Period(last, "M")) + 1):
        s, v = site["series_id"].to_numpy(), site["vehicle_id"].to_numpy()
        ok = (before[s, start - 1] <= max_before) & (around[v, start - 1] >= min_vehicle) & ~np.isin(series.group[s], list(used))
        pick = site.iloc[rng.choice(np.flatnonzero(ok))]
        used.add(series.group[pick["series_id"]])
        rows.append({**pick, "start": start})
    return pd.DataFrame(rows)


def plant(series: SeriesSet, rows: np.ndarray, start: np.ndarray, extra: np.ndarray, severe: np.ndarray) -> SeriesSet:
    """A copy of the series with `extra` (sites, duration) complaints added from each start month."""
    counts, sev = series.counts.copy(), series.severe.copy()
    for r, t, e, s in zip(rows, start, extra, severe):
        stop = min(t + len(e), counts.shape[1])
        counts[r, t:stop] += e[:stop - t].astype(counts.dtype)
        sev[r, t:stop] += s[:stop - t].astype(sev.dtype)
    return SeriesSet(series.keys, series.months, counts, sev, series.group)


def found_after(raised: np.ndarray, rows: np.ndarray, start: np.ndarray, within: int = 12) -> np.ndarray:
    """Months from the start of the defect until its own series raises an alert; NaN when it never does."""
    out = np.full(len(rows), np.nan)
    for i, (r, t) in enumerate(zip(rows, start)):
        hit = np.flatnonzero(raised[r, t:t + within])
        if len(hit):
            out[i] = hit[0] + 1
    return out
