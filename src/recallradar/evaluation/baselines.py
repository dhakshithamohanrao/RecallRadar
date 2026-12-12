"""The bar to beat: simple detectors on the official NHTSA component field, and pure chance.

Every method is compared at the same alert budget (alerts per month on the dev period).
Otherwise the method that raises the most alerts would look best.
"""
from itertools import product

import numpy as np
import pandas as pd

from recallradar.alerts.alert_rules import alert_months, alert_table
from recallradar.evaluation.lead_time import alert_outcomes, recall_outcomes
from recallradar.evaluation.metrics import summarise
from recallradar.timeseries.build_series import SeriesSet


def chance_score(counts: np.ndarray, seed: int = 42) -> np.ndarray:
    """Random scores: alerts on random series among those with enough complaints that month."""
    return np.random.default_rng(seed).random(counts.shape)


def detectable_recalls(series: SeriesSet, pairs: pd.DataFrame, min_complaints: int = 5,
                       months: int = 12) -> set:
    """Recalls with at least `min_complaints` on a matched series in the year before them."""
    total = np.cumsum(np.pad(series.counts, ((0, 0), (1, 0))), axis=1)
    end = series.months.get_indexer(pairs["event_date"].dt.to_period("M"))
    ok = end >= 0
    s, e = pairs["series_id"].to_numpy()[ok], end[ok]
    before = total[s, e] - total[s, np.maximum(e - months, 0)]
    per_recall = pd.Series(before).groupby(pairs["event_id"].to_numpy()[ok]).max()
    return set(per_recall[per_recall >= min_complaints].index)


def period(cfg: dict, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = cfg["split"]["dev_alerts_from" if name == "dev" else "test_start"]
    return pd.Timestamp(start), pd.Timestamp(cfg["split"][f"{name}_end"])


def make_alerts(series: SeriesSet, score: np.ndarray, setting: dict, cfg: dict) -> pd.DataFrame:
    raised = alert_months(score, series.counts, setting["threshold"], setting["min_count"],
                          setting["consecutive"], cfg["detection"]["cooldown_months"], series.group)
    return alert_table(series, raised, score)


def evaluate(alerts: pd.DataFrame, recalls: pd.DataFrame, recall_pairs: pd.DataFrame,
             event_pairs: pd.DataFrame, cfg: dict, name: str, n_boot: int = 0,
             detectable: set | None = None) -> dict:
    """Headline numbers for one period. recall_pairs: recalls only; event_pairs: recalls and
    investigations, used to decide whether an alert was false."""
    ev, (start, end) = cfg["evaluation"], period(cfg, name)
    in_period = recalls[recalls["recall_date"].between(start, end)]
    outcomes = recall_outcomes(in_period, recall_pairs, alerts, ev["max_lead_months"],
                               ev["late_window_months"])
    # On dev, the follow-up of an alert must also end inside dev, so that no test-period
    # recall can influence a threshold. Test alerts have a full year of follow-up in the data.
    last = end - pd.DateOffset(months=ev["false_alarm_window_months"]) if name == "dev" else end
    judged = alerts[alerts["alert_date"].between(start, last)]
    confirmed = alert_outcomes(judged, event_pairs, ev["false_alarm_window_months"])
    months = (last.to_period("M") - start.to_period("M")).n + 1
    return summarise(outcomes, confirmed, months, n_boot, detectable)


def threshold_for_budget(series: SeriesSet, score: np.ndarray, setting: dict, cfg: dict) -> float:
    """The lowest threshold that stays within the alert budget on the dev period."""
    start, end = period(cfg, "dev")
    cols = (series.months >= start.to_period("M")) & (series.months <= end.to_period("M"))
    budget = cfg["evaluation"]["alerts_per_month"] * cols.sum()
    eligible = score[:, cols][series.counts[:, cols] >= setting["min_count"]]
    grid = np.unique(np.quantile(eligible[np.isfinite(eligible)], np.linspace(0, 0.9999, 400)))
    lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        raised = alert_months(score, series.counts, grid[mid], setting["min_count"],
                              setting["consecutive"], cfg["detection"]["cooldown_months"], series.group)
        lo, hi = (mid + 1, hi) if raised[:, cols].sum() > budget else (lo, mid)
    return float(grid[lo])


def tune_on_dev(series: SeriesSet, score: np.ndarray, recalls: pd.DataFrame, recall_pairs, event_pairs,
                cfg: dict, min_counts=(3, 5, 8), consecutive=(1, 2)) -> tuple[dict, pd.DataFrame]:
    """Try the rule settings on dev at the fixed alert budget; keep the best dev coverage."""
    rows = []
    for mc, k in product(min_counts, consecutive):
        setting = {"min_count": mc, "consecutive": k}
        setting["threshold"] = threshold_for_budget(series, score, setting, cfg)
        res = evaluate(make_alerts(series, score, setting, cfg), recalls, recall_pairs, event_pairs,
                       cfg, "dev")
        rows.append({**setting, **res})
    table = pd.DataFrame(rows).sort_values(["coverage", "false_alarm_rate"], ascending=[False, True])
    best = table.iloc[0]
    return {"min_count": int(best["min_count"]), "consecutive": int(best["consecutive"]),
            "threshold": float(best["threshold"])}, table
