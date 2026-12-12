"""Turn abnormal months into alerts: minimum count, consecutive months, cooldown."""
import numpy as np
import pandas as pd

from recallradar.timeseries.build_series import SeriesSet


def alert_months(score: np.ndarray, counts: np.ndarray, threshold: float, min_count: int,
                 consecutive: int = 1, cooldown: int = 12) -> np.ndarray:
    """Boolean (series, months): True where an alert is raised.

    An alert needs `consecutive` abnormal months in a row ending in this month. After an alert
    the series stays quiet for `cooldown` months. Only past and current months are used.
    """
    with np.errstate(invalid="ignore"):
        abnormal = (score >= threshold) & (counts >= min_count)
    run = np.zeros(len(counts), dtype=int)
    quiet_until = np.zeros(len(counts), dtype=int)
    out = np.zeros(counts.shape, dtype=bool)
    for t in range(counts.shape[1]):
        run = np.where(abnormal[:, t], run + 1, 0)
        fire = (run >= consecutive) & (t >= quiet_until)
        out[fire, t] = True
        quiet_until[fire] = t + 1 + cooldown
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
