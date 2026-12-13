"""Learned priority of a warning: how likely does this series lead to a recall or investigation?

Features describe one series at the end of one month and use nothing from later months. The model
is trained walk-forward: to score year Y it only sees months whose 12-month outcome was already
known on 1 January of Y, and recall links taken from complaints received before that day.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from recallradar.timeseries.build_series import SeriesSet
from recallradar.timeseries.detectors import rolling_sum, window_poisson_score
from recallradar.utils.logger import get_logger

log = get_logger("risk_model")
HISTORY = ["months_since_investigation", "months_since_recall"]
NEVER = 99


def months_since(series: SeriesSet, pairs: pd.DataFrame) -> np.ndarray:
    """Months since the last known event on the series; an event counts from the month after it."""
    n = len(series.months)
    out = np.full(series.counts.shape, NEVER, dtype=np.int16)
    col = series.months.get_indexer(pairs["event_date"].dt.to_period("M"))
    for s, j in zip(pairs["series_id"].to_numpy(), col):
        if 0 <= j < n - 1:
            out[s, j + 1:] = np.minimum(out[s, j + 1:], np.arange(n - j - 1))
    return out


class FeatureBuilder:
    """All features as (series, months) arrays; rows are taken for the months that qualify."""

    def __init__(self, series: SeriesSet, vehicle: SeriesSet, recalls: pd.DataFrame, investigations: pd.DataFrame):
        v = series.keys.merge(vehicle.keys.assign(_v=np.arange(len(vehicle.keys))),
                              on=["make", "model", "year_group"], how="left")["_v"].to_numpy()
        year = np.array([m.year for m in series.months])
        issue = pd.factorize(series.keys["issue_id"])[0]
        r3, r12, v12 = rolling_sum(series.counts, 3), rolling_sum(series.counts, 12), rolling_sum(vehicle.counts, 12)
        per_issue = np.zeros((issue.max() + 1, r12.shape[1]))
        np.add.at(per_issue, issue, r12)
        # Disproportionality, as used for drug side effects: is this failure more common on this
        # vehicle than its share on all other vehicles would suggest?
        elsewhere = (per_issue[issue] - r12) / np.maximum(v12.sum(axis=0) - v12[v], 1)
        expected = np.maximum(v12[v] * elsewhere, 0.5)
        spread = np.zeros_like(per_issue)
        np.add.at(spread, issue, (r3 >= 2).astype(float))
        sev12 = rolling_sum(series.severe, 12)
        first = np.where(series.counts.any(axis=1), (series.counts > 0).argmax(axis=1), 0)
        t = np.arange(len(series.months))
        self.recent = r3
        self.component = pd.Categorical(series.keys["component_group"]).codes
        self.arrays = {
            "complaints_3m": r3, "complaints_12m": r12, "vehicle_complaints_12m": v12[v],
            "share_of_vehicle": r12 / np.maximum(v12[v], 1), "lift_vs_other_vehicles": r12 / expected,
            "disproportionality": np.minimum(-poisson.logsf(r12 - 1, expected) / np.log(10), 300),
            "growth": np.minimum(np.nan_to_num(window_poisson_score(series.counts, 3)), 300),
            "severe_12m": sev12, "severe_share": sev12 / np.maximum(r12, 1),
            "complaints_ever": np.cumsum(series.counts, axis=1),
            "vehicle_age": year[None, :] - series.keys["year_group"].to_numpy()[:, None],
            "months_since_first": t[None, :] - first[:, None],
            "vehicles_with_issue": spread[issue],
            "months_since_investigation": months_since(series, investigations),
            "months_since_recall": months_since(series, recalls)}

    def rows(self, s: np.ndarray, t: np.ndarray, history: bool = True, drop: tuple = ()) -> pd.DataFrame:
        """`drop` names features to leave out, for the ablation study."""
        names = [n for n in self.arrays if (history or n not in HISTORY) and n not in drop]
        out = pd.DataFrame({n: self.arrays[n][s, t] for n in names})
        return out if "component" in drop else out.assign(component=self.component[s])


def label_months(series: SeriesSet, events: pd.DataFrame, window: int = 12) -> np.ndarray:
    """True where an event happens in the `window` months after the month."""
    out = np.zeros(series.counts.shape, dtype=bool)
    e = events[["series_id", "event_date"]].drop_duplicates()
    for s, j in zip(e["series_id"].to_numpy(), series.months.get_indexer(e["event_date"].dt.to_period("M"))):
        if j >= 0:
            out[s, max(0, j - window):j] = True
    return out


def walk_forward_scores(builder: FeatureBuilder, series: SeriesSet, events_known_at, years: range, min_recent: int = 3,
                        history: bool = True, seed: int = 42, drop: tuple = (), born: np.ndarray | None = None,
                        class_weight: str | None = None) -> tuple[np.ndarray, dict]:
    """(scores, models by year). `events_known_at(date)` returns the event-series pairs that could
    be known on that date. Months that do not qualify stay NaN.

    class_weight="balanced" gives the rare positive months as much weight as all others together.
    born: first month (column) in which a series may be scored, for issues that were only found later.
    The model of a year does not learn from issues that nobody knew on 1 January of that year."""
    from lightgbm import LGBMClassifier
    month_year = np.array([m.year for m in series.months])
    out, models = np.full(series.counts.shape, np.nan, dtype=np.float32), {}
    s_all, t_all = np.nonzero(builder.recent >= min_recent)
    born = np.zeros(len(series.counts), dtype=int) if born is None else born
    for year in years:
        now = pd.Timestamp(f"{year}-01-01")
        last = series.months.get_loc(pd.Period(f"{year - 1}-01", "M")) - 1     # outcome closed before `now`
        y = label_months(series, events_known_at(now))
        train = (t_all >= 12) & (t_all <= last) & (born[s_all] < series.months.get_loc(pd.Period(f"{year}-01", "M")))
        model = LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=200, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, random_state=seed, verbose=-1,
                               class_weight=class_weight)
        model.fit(builder.rows(s_all[train], t_all[train], history, drop), y[s_all[train], t_all[train]])
        use = (month_year[t_all] == year) & (t_all >= born[s_all])
        out[s_all[use], t_all[use]] = model.predict_proba(builder.rows(s_all[use], t_all[use], history, drop))[:, 1]
        models[year] = model
        log.info("  %d: learned from %s past months, scored %s", year, f"{train.sum():,}", f"{use.sum():,}")
    return out, models


def apply_models(builder: FeatureBuilder, series: SeriesSet, models: dict, min_recent: int = 3) -> np.ndarray:
    """Score other counts with models that are already trained (for planted defects)."""
    month_year = np.array([m.year for m in series.months])
    out = np.full(series.counts.shape, np.nan, dtype=np.float32)
    s, t = np.nonzero(builder.recent >= min_recent)
    for year, model in models.items():
        use = month_year[t] == year
        if use.any():
            out[s[use], t[use]] = model.predict_proba(builder.rows(s[use], t[use], False))[:, 1]
    return out
