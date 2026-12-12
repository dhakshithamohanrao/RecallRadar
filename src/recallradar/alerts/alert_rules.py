"""Turn abnormal months into alerts: minimum count, consecutive months, cooldown."""
import numpy as np
import pandas as pd

from recallradar.timeseries.build_series import SeriesSet


def alert_months(score: np.ndarray, counts: np.ndarray, threshold: float, min_count: int,
                 consecutive: int = 1, cooldown: int = 12,
                 group: np.ndarray | None = None) -> np.ndarray:
    """Boolean (series, months): True where an alert is raised.

    An alert needs `consecutive` abnormal months in a row ending in this month. After an alert
    the series stays quiet for `cooldown` months. Only past and current months are used.

    `group` (one code per series) shares the cooldown: of several series of one group that fire in
    a month only the strongest raises the alert, and the whole group is quiet afterwards. Otherwise
    one bad car would fill the list with five versions of the same warning.
    """
    group = np.arange(len(counts)) if group is None else group
    with np.errstate(invalid="ignore"):
        abnormal = (score >= threshold) & (counts >= min_count)
    run = np.zeros(len(counts), dtype=int)
    quiet_until = np.zeros(group.max() + 1, dtype=int)
    out = np.zeros(counts.shape, dtype=bool)
    for t in range(counts.shape[1]):
        run = np.where(abnormal[:, t], run + 1, 0)
        fire = np.flatnonzero((run >= consecutive) & (t >= quiet_until[group]))
        fire = fire[np.argsort(-score[fire, t], kind="stable")]
        fire = fire[np.unique(group[fire], return_index=True)[1]]      # strongest per group
        out[fire, t] = True
        quiet_until[group[fire]] = t + 1 + cooldown
    return out


def top_alerts(score: np.ndarray, eligible: np.ndarray, per_month: int, cooldown: int = 12,
               group: np.ndarray | None = None) -> np.ndarray:
    """Every month, the `per_month` highest scores among eligible series that are not quiet.

    This is how an analyst team works: a fixed number of new warnings to review each month. It also
    gives every method exactly the same budget, in the test period too."""
    group = np.arange(len(score)) if group is None else group
    quiet_until = np.zeros(group.max() + 1, dtype=int)
    out = np.zeros(score.shape, dtype=bool)
    for t in range(score.shape[1]):
        ok = np.flatnonzero(eligible[:, t] & np.isfinite(score[:, t]) & (t >= quiet_until[group]))
        ok = ok[np.argsort(-score[ok, t], kind="stable")]
        ok = ok[np.sort(np.unique(group[ok], return_index=True)[1])][:per_month]
        out[ok, t] = True
        quiet_until[group[ok]] = t + 1 + cooldown
    return out


def alert_table(series: SeriesSet, raised: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """One row per alert. alert_date is the first day AFTER the month: the count of a month is
    only known once the month is over, so this is the earliest day anyone could have seen it."""
    s, t = np.nonzero(raised)
    out = series.keys.iloc[s].reset_index(drop=True)
    out.insert(0, "series_id", s)
    out["alert_month"] = series.months[t].astype(str)
    out["alert_date"] = (series.months[t] + 1).to_timestamp()
    out["count"], out["severe"] = series.counts[s, t], series.severe[s, t]
    out["score"] = score[s, t]
    return out.sort_values(["alert_date", "series_id"]).reset_index(drop=True)
