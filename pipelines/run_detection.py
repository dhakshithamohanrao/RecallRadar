"""Stage 3: monitor every issue on every vehicle group and raise alerts.

Run from the project root:  python pipelines/run_detection.py
"""
import pickle
import time

import numpy as np
import pandas as pd

from recallradar.alerts.alert_rules import (
    alert_table,
    known_problem,
    shared_alerts,
    top_alerts,
)
from recallradar.alerts.risk_model import FeatureBuilder, walk_forward_scores
from recallradar.alerts.severity import severity_score
from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.timeseries.detectors import rolling_sum, window_poisson_score
from recallradar.timeseries.issue_series import build_monitor, unassigned_pool
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger, run_id
from recallradar.utils.paths import resolve
from recallradar.utils.tracking import register_model

log = get_logger("run_detection")


def score_monitor(series, vehicle, tables: dict, cfg: dict, history: bool = False, drop: tuple = (), born=None):
    """Learned risk per series and month, walk-forward. Labels: a recall or investigation on the
    same vehicle and component within 12 months. `history` adds known investigations and recalls."""
    rec, events = event_pairs(tables, series.keys, cfg)
    inv = events[events["event_id"].isin(tables["investigations"]["investigation_id"])]
    builder = FeatureBuilder(series, vehicle, rec, inv)
    years = range(cfg["detection"]["first_year"], series.months[-1].year + 1)
    scores, models = walk_forward_scores(builder, series, lambda d: events[events["event_date"] < d], years,
                                         cfg["detection"]["min_recent"], history, cfg["seed"], drop, born)
    return scores, builder, models


def raise_alerts(series, scores: np.ndarray, builder, cfg: dict) -> pd.DataFrame:
    """Version 1 of the method: one ranking fills all places. Still used to compare methods."""
    d = cfg["detection"]
    raised = top_alerts(scores, builder.recent >= d["min_recent"], cfg["evaluation"]["alerts_per_month"],
                        d["cooldown_months"], series.group)
    return describe(series, raised, scores, builder)


def raise_combined_alerts(series, scores: np.ndarray, builder, events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Version 2: some places for the fastest growing problems, the rest for the ranking, none for known problems."""
    d, growth = cfg["detection"], window_poisson_score(series.counts, 3)
    ok = (builder.recent >= d["min_recent"]) & ~known_problem(series, events, d["skip_known_months"])
    ok[:, :series.months.get_loc(pd.Period(f"{d['first_year']}-01", "M"))] = False
    raised = shared_alerts([(growth, ok, d["growth_places"]), (scores, ok, cfg["evaluation"]["alerts_per_month"] - d["growth_places"])],
                           d["cooldown_months"], series.group)
    alerts = describe(series, raised > 0, np.nan_to_num(scores), builder)
    t = series.months.get_indexer(pd.PeriodIndex(alerts["alert_month"], freq="M"))
    return alerts.assign(reason=np.where(raised[alerts["series_id"], t] == 1, "fast growth", "ranking"))


def describe(series, raised: np.ndarray, scores: np.ndarray, builder) -> pd.DataFrame:
    alerts = alert_table(series, raised, scores).rename(columns={"score": "risk"})
    s, t = alerts["series_id"].to_numpy(), series.months.get_indexer(pd.PeriodIndex(alerts["alert_month"], freq="M"))
    for col in ("complaints_3m", "complaints_12m", "severe_12m", "growth", "lift_vs_other_vehicles", "vehicles_with_issue"):
        alerts[col] = builder.arrays[col][s, t]
    alerts["severity_score"] = severity_score(alerts["severe_12m"], alerts["complaints_12m"], alerts["growth"])
    return alerts.drop(columns=["count", "severe"])


def pool_alerts(monitor, cfg: dict, per_month: int = 5) -> pd.DataFrame:
    """The strongest growth among complaints that fit no known issue, by make and component."""
    pool = unassigned_pool(monitor, cfg)
    recent, growth = rolling_sum(pool.counts, 3), window_poisson_score(pool.counts, 3)
    start = pool.months.get_loc(pd.Period(f"{cfg['detection']['first_year']}-01", "M"))
    ok = (recent >= 10) & (growth >= 3)
    ok[:, :start] = False
    a = alert_table(pool, top_alerts(growth, ok, per_month, cfg["detection"]["cooldown_months"]), growth)
    a["complaints_3m"] = recent[a["series_id"], pool.months.get_indexer(pd.PeriodIndex(a["alert_month"], freq="M"))]
    return a.rename(columns={"score": "growth"}).drop(columns=["model", "year_group", "count", "severe"])


def main() -> None:
    cfg, start, folder = load_config(), time.time(), resolve(load_config()["paths"]["processed"])
    tables = load_tables(cfg)
    monitor = build_monitor(tables["complaints"], cfg)
    log.info("%s series over %d months", f"{len(monitor.series.keys):,}", len(monitor.series.months))
    scores, builder, models = score_monitor(monitor.series, monitor.vehicle, tables, cfg)
    alerts = raise_combined_alerts(monitor.series, scores, builder, event_pairs(tables, monitor.series.keys, cfg)[1], cfg)
    alerts = alerts.merge(monitor.issues[["issue_id", "keywords"]], on="issue_id").sort_values(["alert_date", "risk"], ascending=[True, False])
    alerts.insert(0, "alert_id", [f"A{i:05d}" for i in range(1, len(alerts) + 1)])
    pool = pool_alerts(monitor, cfg)
    log.info("%s alerts (%s to %s), %s coarse alerts on unknown problems", f"{len(alerts):,}", alerts["alert_month"].min(),
             alerts["alert_month"].max(), f"{len(pool):,}")

    alerts.to_parquet(folder / "alerts.parquet", index=False)
    pool.to_parquet(folder / "pool_alerts.parquet", index=False)
    monitor.issues.to_parquet(folder / "monitored_issues.parquet", index=False)
    monitor.assigned.to_parquet(folder / "complaint_family.parquet", index=False)
    with open(folder / "monitor.pkl", "wb") as f:                    # reused by run_evaluation.py
        pickle.dump({"series": monitor.series, "vehicle": monitor.vehicle, "scores": scores}, f)
    gain = pd.Series(models[max(models)].booster_.feature_importance("gain"), models[max(models)].feature_name_)
    (100 * gain / gain.sum()).sort_values(ascending=False).round(1).rename("importance").to_csv(folder / "feature_importance.csv")
    newest = max(models)
    version = register_model(cfg, models[newest], {"year": newest, "seed": cfg["seed"], **cfg["detection"]},
                             {"series": len(monitor.series.keys), "alerts": len(alerts), "alerts_last_month": int((alerts["alert_month"] == alerts["alert_month"].max()).sum())},
                             {"last_month": str(monitor.series.months[-1]), "run": run_id()})
    log.info("Risk model of %d: %s", newest, f"registry version {version}" if version else "not registered (no MLflow here)")
    log.info("Detection finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
