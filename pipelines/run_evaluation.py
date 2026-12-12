"""Stage 4: tune every method on the dev period and score it once on the test period.

Run from the project root:  python pipelines/run_evaluation.py
"""
import os
import time

import pandas as pd

from recallradar.evaluation.baselines import (
    chance_score,
    detectable_recalls,
    evaluate,
    make_alerts,
    tune_on_dev,
)
from recallradar.evaluation.match_recalls import match_events
from recallradar.nlp.keywords import keyword_groups
from recallradar.timeseries.build_series import build_series, explode_groups, usable
from recallradar.timeseries.detectors import poisson_score, ratio_score
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
log = get_logger("run_evaluation")
SHOW = ["method", "recalls", "early", "late", "missed", "coverage", "coverage_low", "coverage_high",
        "coverage_detectable", "median_lead_weeks", "alerts_per_month", "false_alarm_rate"]


def load_tables(cfg: dict) -> dict[str, pd.DataFrame]:
    folder = resolve(cfg["paths"]["interim"])
    return {n: pd.read_parquet(folder / f"{n}.parquet")
            for n in ("complaints", "recalls", "investigations")}


def event_pairs(tables: dict, keys: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recall-series pairs, recall and investigation pairs)."""
    size = cfg["series"]["year_bin"]
    rec = match_events(tables["recalls"], keys, "campaign_no", "recall_date", size)
    inv = match_events(tables["investigations"], keys, "investigation_id", "open_date", size)
    return rec, pd.concat([rec, inv], ignore_index=True)


def log_to_mlflow(cfg: dict, experiment: str, name: str, setting: dict, dev: dict, test: dict) -> None:
    import mlflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**setting, "year_bin": cfg["series"]["year_bin"],
                           "alert_budget": cfg["evaluation"]["alerts_per_month"]})
        for split, res in (("dev", dev), ("test", test)):
            mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in res.items() if pd.notna(v)})
        mlflow.log_artifact(str(resolve("config/config.yaml")))


def keyword_tagged(tables: dict, cfg: dict) -> pd.DataFrame:
    """Complaints with component groups taken from the text instead of the official label."""
    cache = resolve(cfg["paths"]["processed"]) / "keyword_groups.parquet"
    c = usable(tables["complaints"])
    if not cache.exists():
        log.info("Reading keywords in %s texts (a few minutes, cached afterwards)", f"{len(c):,}")
        pd.DataFrame({"odi_no": c["odi_no"], "groups": keyword_groups(c["text"])}).to_parquet(cache, index=False)
    groups = pd.read_parquet(cache).set_index("odi_no")["groups"]
    return c.assign(component_groups=c["odi_no"].map(groups).fillna("Other"))


def score_method(name: str, series, score, tables: dict, pairs: tuple, detectable: set, cfg: dict,
                 experiment: str = "baselines") -> list[dict]:
    """Tune on dev, score dev and test, log to MLflow. Returns one row per period."""
    rec, events = pairs
    setting, _ = tune_on_dev(series, score, tables["recalls"], rec, events, cfg)
    alerts = make_alerts(series, score, setting, cfg)
    res = {p: evaluate(alerts, tables["recalls"], rec, events, cfg, p,
                       cfg["evaluation"]["bootstrap_samples"], detectable) for p in ("dev", "test")}
    r = res["test"]
    log.info("%-28s test: coverage %.1f%% (detectable %.1f%%), lead %.0f weeks, false alarms %.1f%%", name,
             100 * r["coverage"], 100 * r["coverage_detectable"], r["median_lead_weeks"],
             100 * r["false_alarm_rate"])
    log_to_mlflow(cfg, experiment, name, setting, res["dev"], res["test"])
    return [{"method": name, "period": p, **setting, **v} for p, v in res.items()]


def chance_rows(series, tables: dict, pairs: tuple, detectable: set, cfg: dict) -> list[dict]:
    """Random alerts on busy series, repeated with different seeds; mean and 95% range."""
    n, out = cfg["evaluation"]["chance_runs"], []
    setting, _ = tune_on_dev(series, chance_score(series.counts, 0), tables["recalls"], *pairs, cfg)
    runs = [make_alerts(series, chance_score(series.counts, seed), setting, cfg) for seed in range(n)]
    for p in ("dev", "test"):
        r = pd.DataFrame([evaluate(a, tables["recalls"], *pairs, cfg, p, 0, detectable) for a in runs])
        row = {"method": "Chance (random busy series)", "period": p, **setting, **r.mean().to_dict()}
        for col, name in (("coverage", "coverage"), ("false_alarm_rate", "far"), ("median_lead_weeks", "lead")):
            row[f"{name}_low"], row[f"{name}_high"] = r[col].quantile([.025, .975])
        out.append(row)
    log.info("%-28s test: coverage %.1f%% (mean of %d runs)", "Chance", 100 * out[1]["coverage"], n)
    return out


def run_baselines(cfg: dict, tables: dict) -> pd.DataFrame:
    d, ev = cfg["detection"], cfg["evaluation"]
    args = (d["baseline_months"], d["expected_floor"])
    official = build_series(explode_groups(usable(tables["complaints"])), "component_group", cfg)
    pairs = event_pairs(tables, official.keys, cfg)
    detectable = detectable_recalls(official, pairs[0], ev["signal_min_complaints"])
    log.info("Official component: %s series, %s recalls matched, %s detectable", f"{len(official.keys):,}",
             f"{pairs[0]['event_id'].nunique():,}", f"{len(detectable):,}")
    pd.Series(sorted(detectable), name="campaign_no").to_frame().to_parquet(
        resolve(cfg["paths"]["processed"]) / "detectable_recalls.parquet", index=False)

    rows = chance_rows(official, tables, pairs, detectable, cfg)
    common = (tables, pairs, detectable, cfg)
    rows += score_method("A: count vs average", official, ratio_score(official.counts, *args), *common)
    rows += score_method("A2: Poisson test", official, poisson_score(official.counts, *args), *common)

    keyword = build_series(explode_groups(keyword_tagged(tables, cfg)), "component_group", cfg)
    kw_pairs = event_pairs(tables, keyword.keys, cfg)
    rows += score_method("B: keywords + Poisson", keyword, poisson_score(keyword.counts, *args),
                         tables, kw_pairs, detectable, cfg)
    return pd.DataFrame(rows)


def main() -> None:
    cfg, start = load_config(), time.time()
    results = run_baselines(cfg, load_tables(cfg))
    out = resolve(cfg["paths"]["processed"]) / "baseline_results.csv"
    results.to_csv(out, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for p in ("dev", "test"):
            print(f"\n{p.upper()} PERIOD\n" + results[results["period"] == p][SHOW].round(3).to_string(index=False))
    log.info("Evaluation finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
