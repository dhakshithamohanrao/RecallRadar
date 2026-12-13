"""Stage 4: compare every method on the test period and grade the alerts.

Run run_detection.py first. From the project root:  python pipelines/run_evaluation.py
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd
from run_baselines import keyword_tagged
from run_detection import raise_alerts, score_monitor

from recallradar.evaluation.baselines import detectable_recalls, evaluate
from recallradar.evaluation.citations import citing_complaints, recall_issues
from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.evaluation.lead_time import earlier_step, recall_outcomes
from recallradar.evaluation.metrics import bootstrap_ci
from recallradar.timeseries.detectors import poisson_score, ratio_score, window_poisson_score
from recallradar.timeseries.issue_series import build_monitor, official_series
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve
from recallradar.utils.tracking import log_run

log = get_logger("run_evaluation")


class Grader:
    """Grades the alerts of one set of series on three questions: was the warning right, how many
    recalls had one, and did it name the failure the recall was about?"""

    def __init__(self, series, tables: dict, cfg: dict, detectable: set, links: pd.DataFrame | None):
        self.series, self.tables, self.cfg, self.detectable = series, tables, cfg, detectable
        self.pairs = event_pairs(tables, series.keys, cfg)
        self.links = None
        if links is not None:
            p = self.pairs[0].assign(issue_id=series.keys["issue_id"].to_numpy()[self.pairs[0]["series_id"]])
            self.links = p.merge(links[["campaign_no", "issue_id"]], left_on=["event_id", "issue_id"],
                                 right_on=["campaign_no", "issue_id"])[["event_id", "event_date", "series_id"]]
            self.linked = tables["recalls"][tables["recalls"]["campaign_no"].isin(self.links["event_id"])]

    def grade(self, alerts: pd.DataFrame, n_boot: int = 0) -> dict:
        out, new = {}, self.only_new(alerts)
        for p in ("dev", "test"):
            r = evaluate(alerts, self.tables["recalls"], *self.pairs, self.cfg, p, n_boot, self.detectable)
            r["precision"] = 1 - r.pop("false_alarm_rate")
            if n_boot:
                r["precision_low"], r["precision_high"] = 1 - r.pop("far_high"), 1 - r.pop("far_low")
            if self.links is not None:
                f = evaluate(alerts, self.linked, self.links, self.pairs[1], self.cfg, p)
                r["linked_recalls"], r["right_failure"] = f["recalls"], f["coverage"]
                r["right_failure_lead"] = f["median_lead_weeks"]
            f = evaluate(new, self.tables["recalls"], *self.pairs, self.cfg, p, n_boot, self.detectable)
            r["new_alerts"], r["new_precision"], r["new_coverage"] = f["alerts"], 1 - f["false_alarm_rate"], f["coverage"]
            if n_boot:
                r["new_precision_low"], r["new_precision_high"] = 1 - f["far_high"], 1 - f["far_low"]
                r["new_coverage_low"], r["new_coverage_high"] = f["coverage_low"], f["coverage_high"]
            out[p] = r
        return out

    def only_new(self, alerts: pd.DataFrame) -> pd.DataFrame:
        """Alerts without a recall or investigation on the same vehicle and component in the year before."""
        return alerts[earlier_step(alerts, self.pairs[1]).isna()]


def simple_alerts(series, score: np.ndarray, builder, cfg: dict) -> pd.DataFrame:
    start = series.months.get_loc(pd.Period(f"{cfg['detection']['first_year']}-01", "M"))
    score = score.astype(float).copy()
    score[:, :start] = np.nan                       # every method starts on the same day
    return raise_alerts(series, score, builder, cfg)


def recall_links(complaints: pd.DataFrame, monitor, recalls: pd.DataFrame) -> pd.DataFrame:
    citing = citing_complaints(complaints, monitor.assigned, set(recalls["campaign_no"]))
    citing = citing[citing["issue_id"].isin(monitor.issues["issue_id"])]
    return recall_issues(citing, monitor.issues.set_index("issue_id")["component_group"], recalls)


def save_outcomes(g: Grader, tables: dict, detectable: set, folder, cfg: dict) -> None:
    """The recall table of the dashboard uses the warnings of the current version, see run_smarter.py for its comparison."""
    ev = cfg["evaluation"]
    a = g.only_new(pd.read_parquet(folder / "alerts.parquet"))
    out = recall_outcomes(tables["recalls"], g.pairs[0], a, ev["max_lead_months"], ev["late_window_months"])
    out = out.assign(detectable=out["campaign_no"].isin(detectable), linked=out["campaign_no"].isin(g.links["event_id"]))
    exact = recall_outcomes(g.linked, g.links, a, ev["max_lead_months"], ev["late_window_months"]).set_index("campaign_no")["outcome"]
    out["right_failure"] = out["campaign_no"].map(exact)
    out.to_parquet(folder / "recall_outcomes.parquet", index=False)


def live(cfg: dict, folder) -> None:
    """Monthly refresh: only the recall table of the dashboard, not the comparison of methods."""
    tables = load_tables(cfg)
    monitor = build_monitor(tables["complaints"], cfg)
    official = official_series(tables["complaints"], cfg)
    detectable = detectable_recalls(official, event_pairs(tables, official.keys, cfg)[0], cfg["evaluation"]["signal_min_complaints"])
    links = recall_links(tables["complaints"], monitor, tables["recalls"])
    save_outcomes(Grader(monitor.series, tables, cfg, detectable, links), tables, detectable, folder, cfg)


def main() -> None:
    cfg, start, folder = load_config(), time.time(), resolve(load_config()["paths"]["processed"])
    if "--live" in sys.argv:
        live(cfg, folder)
        log.info("Recall table finished in %.0f s", time.time() - start)
        return
    ev, d, boot = cfg["evaluation"], cfg["detection"], cfg["evaluation"]["bootstrap_samples"]
    tables = load_tables(cfg)
    with open(folder / "monitor.pkl", "rb") as f:
        saved = pickle.load(f)  # nosec B301 - a file this project wrote itself
    monitor = build_monitor(tables["complaints"], cfg)
    issues, vehicle = monitor.series, monitor.vehicle
    assert (issues.keys.to_numpy() == saved["series"].keys.to_numpy()).all(), "run_detection.py is out of date"
    links = recall_links(tables["complaints"], monitor, tables["recalls"])
    links.to_parquet(folder / "recall_links.parquet", index=False)

    official = official_series(tables["complaints"], cfg)
    detectable = detectable_recalls(official, event_pairs(tables, official.keys, cfg)[0], ev["signal_min_complaints"])
    keyword = official_series(tables["complaints"].merge(keyword_tagged(tables, cfg)[["odi_no", "component_groups"]].rename(
        columns={"component_groups": "kw"}), on="odi_no").drop(columns="component_groups").rename(columns={"kw": "component_groups"}), cfg)
    tfidf = build_monitor(tables["complaints"], cfg, "_tfidf")
    base = (d["baseline_months"], d["expected_floor"])

    rows, kept = [], {}

    def add(name: str, grader: Grader, alerts: pd.DataFrame, n_boot: int = boot) -> dict:
        res = grader.grade(alerts, n_boot)
        rows.extend({"method": name, "period": p, **r} for p, r in res.items())
        kept[name] = (grader, alerts)
        t = res["test"]
        log.info("%-44s test: right %.1f%% | recalls %.1f%% | detectable %.1f%% | right failure %s | lead %.0f weeks", name,
                 100 * t["precision"], 100 * t["coverage"], 100 * t["coverage_detectable"],
                 f"{100 * t['right_failure']:.1f}%" if "right_failure" in t else "-", t["median_lead_weeks"])
        log_run(cfg, "evaluation", name, {"alerts_per_month": ev["alerts_per_month"]},
                {f"{p}_{k}": v for p, r in res.items() for k, v in r.items()})
        return res

    def add_random(name: str, grader: Grader, series, builder) -> None:
        runs = [grader.grade(simple_alerts(series, np.random.default_rng(s).random(series.counts.shape), builder, cfg))
                for s in range(ev["chance_runs"])]
        for p in ("dev", "test"):
            r = pd.DataFrame([x[p] for x in runs])
            row = {"method": name, "period": p, **r.mean().to_dict()}
            for k in ("coverage", "precision", "new_coverage", "new_precision"):
                row[f"{k}_low"], row[f"{k}_high"] = r[k].quantile([.025, .975])
            rows.append(row)
        log.info("%-44s test: right %.1f%% | recalls %.1f%%", name, 100 * rows[-1]["precision"], 100 * rows[-1]["coverage"])

    # Official component labels
    g_off = Grader(official, tables, cfg, detectable, None)
    s_off, b_off, _ = score_monitor(official, vehicle, tables, cfg)
    add_random("Random: official component", g_off, official, b_off)
    add("Baseline A: count vs average", g_off, simple_alerts(official, ratio_score(official.counts, *base), b_off, cfg))
    add("Baseline A2: Poisson test", g_off, simple_alerts(official, poisson_score(official.counts, *base), b_off, cfg))
    g_kw = Grader(keyword, tables, cfg, detectable, None)
    b_kw = score_monitor(keyword, vehicle, tables, cfg)[1]
    add("Baseline B: keywords + Poisson test", g_kw, simple_alerts(keyword, poisson_score(keyword.counts, *base), b_kw, cfg))
    add("Official component + learned ranking", g_off, raise_alerts(official, s_off, b_off, cfg))

    # Issues found by clustering
    g_iss = Grader(issues, tables, cfg, detectable, links)
    _, b_iss, _ = score_monitor(issues, vehicle, tables, cfg)
    add_random("Random: issues", g_iss, issues, b_iss)
    add("Issues + growth", g_iss, simple_alerts(issues, window_poisson_score(issues.counts, 3), b_iss, cfg))
    add("Issues + disproportionality", g_iss, simple_alerts(issues, b_iss.arrays["disproportionality"], b_iss, cfg))
    add("Issues + learned ranking (main method)", g_iss, raise_alerts(issues, saved["scores"], b_iss, cfg))
    s_hist = score_monitor(issues, vehicle, tables, cfg, history=True)[0]
    add("Main method + known investigations", g_iss, raise_alerts(issues, s_hist, b_iss, cfg))
    g_tf = Grader(tfidf.series, tables, cfg, detectable, recall_links(tables["complaints"], tfidf, tables["recalls"]))
    s_tf, b_tf, _ = score_monitor(tfidf.series, tfidf.vehicle, tables, cfg)
    add("TF-IDF issues + learned ranking", g_tf, raise_alerts(tfidf.series, s_tf, b_tf, cfg))
    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)

    # Is the difference real? Same recalls for both methods, so the bootstrap is paired.
    lo, hi = pd.Timestamp(cfg["split"]["test_start"]), pd.Timestamp(cfg["split"]["test_end"])
    test = tables["recalls"][tables["recalls"]["recall_date"].between(lo, hi)]
    main_name, pairs = "Issues + learned ranking (main method)", []
    for which in ("all warnings", "new warnings only"):
        early = {n: recall_outcomes(test, g.pairs[0], a if which == "all warnings" else g.only_new(a), ev["max_lead_months"],
                                    ev["late_window_months"]).set_index("campaign_no")["outcome"].eq("early")
                 for n, (g, a) in kept.items()}
        for n, e in early.items():
            if n != main_name:
                diff = early[main_name].astype(int) - e.reindex(early[main_name].index).astype(int)
                low, high = bootstrap_ci(diff, n=2000)
                pairs.append({"warnings": which, "compared_with": n, "extra_coverage": diff.mean(), "low": low, "high": high})
    pd.DataFrame(pairs).to_csv(folder / "paired_differences.csv", index=False)

    save_outcomes(kept[main_name][0], tables, detectable, folder, cfg)
    log.info("Evaluation finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
