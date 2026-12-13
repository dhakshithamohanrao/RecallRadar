"""Stage 5: write the small files the dashboard needs to data/artifacts.

Run from the project root:  python pipelines/run_export.py
"""
import json
import pickle
import sys

import pandas as pd

from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.evaluation.export import (
    alert_evidence,
    backtest_table,
    events_table,
    save,
    series_table,
)
from recallradar.evaluation.lead_time import alert_outcomes, earlier_step
from recallradar.evaluation.states import state_counts
from recallradar.ingestion.download import download_date
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_export")
TRUST = ("by_year", "sensitivity", "planted", "investigations", "bias_volume", "ablation", "labels")
RANKING = ("rank_summary", "calibration", "reliability", "conformal_check", "ranges_check", "warnings_check", "shap_importance", "agreement",
           "cost_grid", "cost_thresholds", "sisters")
SMARTER = ("results", "planted_test", "equal_coverage", "refit", "new_issues", "publicity", "forecast", "detectors_dev")


AI = {"words": "light_words", "issues": "light_issues", "topics": "topics", "briefs": "briefs", "quotes": "brief_quotes"}
AI_RESULTS = ("light", "search", "judges", "extraction", "examples", "full_training", "copies_planted", "copies_real", "briefs_check", "topics_check")


def ranking_tables(folder, live: bool = False) -> dict[str, pd.DataFrame]:
    """Pro phase 4: chance, range and reasons per warning, related warnings, and the checks behind them."""
    chance = pd.read_parquet(folder / "alert_chance.parquet")[["alert_id", "chance", "range_low", "range_high"]]
    alerts = chance.merge(pd.read_parquet(folder / "alert_reasons.parquet"), on="alert_id")
    if live:
        return {"rank_alerts": alerts, "rank_related": pd.read_parquet(folder / "alert_sisters.parquet")}
    monthly = pd.read_csv(folder / "rank_monthly.csv").assign(year=lambda d: d["month"].str[:4].astype(int))
    by_year = monthly.groupby(["year", "score"], as_index=False)[["precision", "ndcg"]].mean()
    return {"rank_alerts": alerts, "rank_related": pd.read_parquet(folder / "alert_sisters.parquet"), "rank_by_year": by_year,
            **{f"rank_{name}": pd.read_csv(folder / f"{name}.csv") for name in RANKING}}


def main() -> None:
    """With --live (the monthly refresh) only the tables that change with new complaints are written; the research
    results of the fixed 2017-2025 periods stay as they are."""
    live, cfg = "--live" in sys.argv, load_config()
    folder, tables = resolve(cfg["paths"]["processed"]), load_tables(cfg)
    with open(folder / "monitor.pkl", "rb") as f:
        series = pickle.load(f)["series"]  # nosec B301 - a file this project wrote itself
    alerts, issues = pd.read_parquet(folder / "alerts.parquet"), pd.read_parquet(folder / "monitored_issues.parquet")
    family = pd.read_parquet(folder / "complaint_family.parquet").set_index("odi_no")["issue_id"]
    complaints = tables["complaints"].assign(issue_id=tables["complaints"]["odi_no"].map(family))
    rec, events = event_pairs(tables, series.keys, cfg)

    window = cfg["evaluation"]["false_alarm_window_months"]
    confirmed = alert_outcomes(alerts, events, window)
    open_until = pd.Timestamp(cfg["scope"]["received_to"]) - pd.DateOffset(months=window)
    alerts["status"] = confirmed.map({True: "confirmed", False: "not confirmed"}).where(confirmed | (alerts["alert_date"] <= open_until), "open")
    alerts["earlier_step"] = earlier_step(alerts, events)
    size = family[family.isin(issues["issue_id"])].value_counts()
    ai, chance = folder / "ai", ranking_tables(folder / "ranking", live)
    tables_out = {
        "alerts": alerts.drop(columns=["series_id"]),
        "pool_alerts": pd.read_parquet(folder / "pool_alerts.parquet").drop(columns=["series_id"]),
        "issues": issues[["issue_id", "component_group", "keywords"]].assign(size=issues["issue_id"].map(size).fillna(0).astype(int)),
        "series": series_table(series), "examples": alert_evidence(alerts, complaints[complaints["issue_id"].notna()], cfg["series"]["year_bin"]),
        "backtest": backtest_table(alerts, rec, pd.read_parquet(folder / "recall_outcomes.parquet"), tables["recalls"]),
        "events": events_table(tables["recalls"], tables["investigations"]),
        "ai_topics": pd.read_parquet(ai / "topics.parquet"), "ai_briefs": pd.read_parquet(ai / "briefs.parquet"),
        "ai_quotes": pd.read_parquet(ai / "brief_quotes.parquet"), "rank_alerts": chance["rank_alerts"], "rank_related": chance["rank_related"],
        "states": state_counts(resolve(cfg["paths"]["raw"]), tables["complaints"])}
    if not live:
        tables_out |= research_tables(folder, chance)
    sizes = save(tables_out, cfg)
    meta = {"data_downloaded": download_date(resolve(cfg["paths"]["raw"])), "last_complaint": str(tables["complaints"]["received_date"].max().date()),
            "complaints": len(tables["complaints"]), "recalls": int(tables["recalls"]["campaign_no"].nunique()), "issues": len(issues),
            "alerts": len(alerts), "test_period": [cfg["split"]["test_start"], cfg["split"]["test_end"]]}
    (resolve(cfg["paths"]["artifacts"]) / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Artifacts (MB): %s", {k: round(v, 2) for k, v in sizes.items()})
    log.info("Alert status: %s", alerts["status"].value_counts().to_dict())


def research_tables(folder, chance: dict) -> dict[str, pd.DataFrame]:
    """Results of the fixed dev and test periods; they only change when the methods change."""
    ai = folder / "ai"
    return {
        "results": pd.read_csv(folder / "results.csv"),
        **{f"trust_{p.stem}": pd.read_csv(p, dtype={"value": str}) for p in sorted((folder / "trust").glob("*.csv")) if p.stem in TRUST},
        **{f"smarter_{p.stem}": pd.read_csv(p) for p in sorted((folder / "smarter").glob("*.csv")) if p.stem in SMARTER},
        **{f"ai_{name}": pd.read_parquet(ai / f"{file}.parquet") for name, file in AI.items() if name in ("words", "issues")},
        **{f"ai_{name}": pd.read_csv(ai / f"{name}.csv") for name in AI_RESULTS},
        **{k: v for k, v in chance.items() if k not in ("rank_alerts", "rank_related")}}


if __name__ == "__main__":
    main()
