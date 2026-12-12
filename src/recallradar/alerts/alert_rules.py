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


def passes_fdr(score: np.ndarray, tested: np.ndarray, rate: float = 0.10) -> np.ndarray:
    """Benjamini-Hochberg per month. Thousands of series are tested every month, so some look abnormal by accident.
    score: -log10 of a p-value. Of the series that pass, about `rate` are expected to be accidents."""
    out = np.zeros(score.shape, dtype=bool)
    for t in range(score.shape[1]):
        s = np.flatnonzero(tested[:, t] & np.isfinite(score[:, t]))
        if len(s) == 0:
            continue
        order = s[np.argsort(-score[s, t], kind="stable")]
        ok = 10.0 ** -score[order, t] <= rate * np.arange(1, len(order) + 1) / len(order)
        if ok.any():
            out[order[:np.flatnonzero(ok).max() + 1], t] = True
    return out


def shared_alerts(lists: list[tuple[np.ndarray, np.ndarray, int]], cooldown: int = 12, group: np.ndarray | None = None) -> np.ndarray:
    """Monthly places shared between several rankings. lists: (score, eligible, places), filled in this order.

    Places that a list cannot fill go to the last list. Returns 0 for no alert, otherwise the number of the list (1, 2, ...)."""
    score = lists[0][0]
    group = np.arange(len(score)) if group is None else group
    quiet_until, out = np.zeros(group.max() + 1, dtype=int), np.zeros(score.shape, dtype=np.int8)
    for t in range(score.shape[1]):
        left = sum(places for _, _, places in lists)
        for number, (s, eligible, places) in enumerate(lists, 1):
            places = left if number == len(lists) else places
            ok = np.flatnonzero(eligible[:, t] & np.isfinite(s[:, t]) & (t >= quiet_until[group]))
            ok = ok[np.argsort(-s[ok, t], kind="stable")]
            ok = ok[np.sort(np.unique(group[ok], return_index=True)[1])][:places]
            out[ok, t] = number
            quiet_until[group[ok]] = t + 1 + cooldown
            left -= len(ok)
    return out


def known_problem(series: SeriesSet, events: pd.DataFrame, months: int = 12) -> np.ndarray:
    """True where a recall or investigation on the same vehicle and component was announced in the `months` before the
    alert date (the day after the month). Announcements are public, so this uses nothing from the future."""
    out = np.zeros(series.counts.shape, dtype=bool)
    e = events[["series_id", "event_date"]].drop_duplicates()
    for s, j in zip(e["series_id"].to_numpy(), series.months.get_indexer(e["event_date"].dt.to_period("M"))):
        if j >= 0:
            out[s, j:j + months] = True
    return out
