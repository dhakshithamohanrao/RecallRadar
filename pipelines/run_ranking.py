"""Pro phase 4: does the learned ranking beat the simple score, and how sure is each warning?

Run from the project root:  python pipelines/run_ranking.py              (all steps)
                            python pipelines/run_ranking.py rank calibrate (some steps)
Choices are made on 2017-2020 (whose outcomes end inside the development years) and reported once on 2022-2025.
Results: data/processed/ranking/.
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd

from recallradar.alerts.alert_rules import alert_table, known_problem, shared_alerts
from recallradar.alerts.confidence import (
    calibrate_for,
    conformal_width,
    ece,
    merged,
    monthly,
    related_warnings,
    reliability,
    venn_abers,
    walk_forward_calibrate,
    yearly_misses,
)
from recallradar.alerts.risk_model import FeatureBuilder, label_months, walk_forward_scores
from recallradar.alerts.severity import severity_score
from recallradar.evaluation.baselines import evaluate
from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.evaluation.lead_time import alert_outcomes
from recallradar.evaluation.metrics import bootstrap_ci
from recallradar.timeseries.detectors import window_poisson_score
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_ranking")
K = 20
MIX = (0.25, 0.5, 0.75)        # weight of the learned ranking in a blend with the simple score
RANKERS = {"risk": "Learned ranking (LightGBM)", "rule": "Simple 0-100 score", "growth": "Growth test (Poisson)",
           "count": "Complaints in 3 months", "random": "Random"}
WORDS = {"complaints_3m": "complaints in the last 3 months", "complaints_12m": "complaints in the last 12 months",
         "vehicle_complaints_12m": "all complaints about this car in 12 months", "share_of_vehicle": "share of this car's complaints",
         "lift_vs_other_vehicles": "times more common than on other cars", "disproportionality": "how unusual for this car (0-300)",
         "growth": "growth (0-300)", "severe_12m": "complaints with a crash, fire or injury", "severe_share": "share with a crash, fire or injury",
         "complaints_ever": "complaints since 2013", "vehicle_age": "age of the car in years", "months_since_first": "months since the first complaint",
         "vehicles_with_issue": "other cars with the same problem now", "component": "the component"}


class Bench:
    """Every month in which a warning was possible, with its outcome and every score."""

    def __init__(self, cfg: dict):
        self.cfg, self.out = cfg, resolve(cfg["paths"]["processed"]) / "ranking"
        self.out.mkdir(exist_ok=True)
        self.tables = load_tables(cfg)
        folder = resolve(cfg["paths"]["processed"])
        with open(folder / "monitor.pkl", "rb") as f:
            m = pickle.load(f)  # nosec B301 - a file this project wrote itself
        self.series, self.vehicle, self.stored = m["series"], m["vehicle"], m["scores"]
        rec, self.events = event_pairs(self.tables, self.series.keys, cfg)
        inv = self.events[self.events["event_id"].isin(self.tables["investigations"]["investigation_id"])]
        self.builder = FeatureBuilder(self.series, self.vehicle, rec, inv)
        self.rec, self.alerts = rec, pd.read_parquet(folder / "alerts.parquet")
        self.scores, self.models = self.ranking(None)
        d, months = cfg["detection"], self.series.months
        ok = (self.builder.recent >= d["min_recent"]) & ~known_problem(self.series, self.events, d["skip_known_months"])
        lo, hi = months.get_loc(pd.Period("2016-01", "M")), months.get_loc(pd.Period(cfg["split"]["test_end"][:7], "M"))
        ok[:, :lo], ok[:, hi + 1:] = False, False
        self.ok = ok
        s, t = np.nonzero(ok)
        self.s, self.t = s, t
        self.year = np.array([months[i].year for i in t])
        self.month = np.array([str(months[i]) for i in t])
        self.y = label_months(self.series, self.events)[s, t].astype(int)
        a = self.builder.arrays
        rule = severity_score(pd.Series(a["severe_12m"][s, t]), pd.Series(a["complaints_12m"][s, t]), pd.Series(a["growth"][s, t])).to_numpy()
        self.score = {"risk": self.scores[s, t], "rule": rule, "growth": np.nan_to_num(window_poisson_score(self.series.counts, 3)[s, t]),
                      "count": a["complaints_3m"][s, t] + 1e-3 * a["complaints_12m"][s, t],
                      "random": np.random.default_rng(cfg["seed"]).random(len(s))}
        self.period = np.where(self.year <= 2020, "dev", np.where(self.year >= 2022, "test", "-"))
        self.period[self.year < 2017] = "-"
        log.info("%s possible warnings 2016-2025, %.1f%% followed by a recall or investigation", f"{len(s):,}", 100 * self.y.mean())

    def ranking(self, class_weight):
        name = self.out / f"models_{class_weight or 'plain'}_{self.series.months[-1]}.pkl"   # new data, new models
        if name.exists():
            with open(name, "rb") as f:
                return pickle.load(f)  # nosec B301 - a file this project wrote itself
        years = range(2016, self.series.months[-1].year + 1)
        got = walk_forward_scores(self.builder, self.series, lambda d: self.events[self.events["event_date"] < d], years,
                                  self.cfg["detection"]["min_recent"], False, self.cfg["seed"], class_weight=class_weight)
        with open(name, "wb") as f:
            pickle.dump(got, f)
        return got

    def save(self, df: pd.DataFrame, name: str) -> None:
        df.to_csv(self.out / f"{name}.csv", index=False)
        log.info("%s\n%s", name, df.round(4).to_string(index=False)[:3000])


def rank(b: Bench) -> None:
    """P4.1, P4.4: precision in the top 20 and NDCG each month, for every score; also a model that weights rare outcomes."""
    same = np.allclose(np.nan_to_num(b.stored[:, b.series.months.year >= 2017]), np.nan_to_num(b.scores[:, b.series.months.year >= 2017]))
    log.info("Retrained ranking equals the stored one from 2017: %s", same)
    balanced, _ = b.ranking("balanced")
    scores = {**b.score, "balanced": balanced[b.s, b.t], **{f"mix_{w}": mix(b, w) for w in MIX}}
    rows, per_month = [], []
    for period in ("dev", "test"):
        i = b.period == period
        for name, sc in scores.items():
            m = monthly(sc[i], b.y[i], b.month[i], K)
            per_month.append(m.assign(period=period, score=name))
            from sklearn.metrics import roc_auc_score
            rows.append({"period": period, "score": name, "precision_at_20": m["precision"].mean(), "ndcg_at_20": m["ndcg"].mean(),
                         "auc": roc_auc_score(b.y[i], sc[i]), "months": len(m), "base_rate": b.y[i].mean()})
    per_month = pd.concat(per_month)
    summary = pd.DataFrame(rows)
    for period in ("dev", "test"):
        p = per_month[per_month["period"] == period].pivot(index="month", columns="score")
        for other in ("rule", "growth", "count", "balanced", *[f"mix_{w}" for w in MIX]):
            for metric in ("precision", "ndcg"):
                diff = (p[metric]["risk"] - p[metric][other]).dropna()
                lo, hi = bootstrap_ci(diff.to_numpy(), n=2000)
                summary.loc[len(summary)] = {"period": period, "score": f"risk minus {other}", f"{metric}_at_20" if metric == "precision" else "ndcg_at_20": diff.mean(),
                                             "auc": np.nan, "months": len(diff), "base_rate": np.nan} | {f"{metric}_low": lo, f"{metric}_high": hi}
    b.save(summary, "rank_summary")
    per_month.to_csv(b.out / "rank_monthly.csv", index=False)


def mix(b: Bench, w: float) -> np.ndarray:
    """Blend of the two rankings: w times the place of the learned score plus (1 - w) times the place of the simple score, within each month."""
    d = pd.DataFrame({"m": b.month, "risk": b.score["risk"], "rule": b.score["rule"]})
    places = d.groupby("m")[["risk", "rule"]].rank(pct=True)
    return (w * places["risk"] + (1 - w) * places["rule"]).to_numpy()


def calibrate(b: Bench) -> None:
    """P4.2: is a stated 20% about 20%? Raw scores, a logistic curve and isotonic steps, each learned on years up to Y-2."""
    rows, rel = [], []
    for method in ("raw", "platt", "isotonic"):
        p = walk_forward_calibrate(b.score["risk"], b.y, b.year, method, first=2016)
        for period, i in (("dev", (b.year >= 2018) & (b.year <= 2020)), ("test", b.period == "test")):
            rows.append({"method": method, "period": period, "ece": ece(p[i], b.y[i]), "brier": np.mean((p[i] - b.y[i]) ** 2),
                         "mean_stated": p[i].mean(), "observed": b.y[i].mean()})
            rel.append(reliability(p[i], b.y[i]).assign(method=method, period=period))
    table = pd.DataFrame(rows)
    chosen = table[table["period"] == "dev"].sort_values("ece")["method"].iat[0]
    b.save(table.assign(chosen=table["method"] == chosen), "calibration")
    pd.concat(rel).to_csv(b.out / "reliability.csv", index=False)


def chosen_method(b: Bench) -> str:
    """Chosen once on 2018-2020 by the calibrate step; the monthly refresh reads it from the published table."""
    file = b.out / "calibration.csv"
    t = pd.read_csv(file) if file.exists() else pd.read_parquet(resolve(b.cfg["paths"]["artifacts"]) / "rank_calibration.parquet")
    return t.loc[t["chosen"], "method"].iat[0]


def ranges(b: Bench) -> None:
    """P4.6: a Venn-Abers range for every warning, and a check of the ranges on 2,000 possible warnings of 2022-2025."""
    a = b.alerts
    t = b.series.months.get_indexer(pd.PeriodIndex(a["alert_month"], freq="M"))
    score, year = b.scores[a["series_id"], t], np.array([b.series.months[i].year for i in t])
    lo, hi = np.empty(len(a)), np.empty(len(a))
    for yr in np.unique(year):
        learn = b.year <= max(yr - 2, 2016)
        i = year == yr
        lo[i], hi[i] = venn_abers(b.score["risk"][learn], b.y[learn], score[i])
        log.info("  ranges %d: %d warnings, learned from %s months", yr, i.sum(), f"{learn.sum():,}")
    method = chosen_method(b)
    chance = calibrate_for(b.score["risk"], b.y, b.year, score, year, method, first=2016)
    learn_only_bench = walk_forward_calibrate(b.score["risk"], b.y, b.year, method, first=2016)
    out = a[["alert_id", "alert_date"]].assign(chance=chance, low=np.minimum(lo, hi), high=np.maximum(lo, hi), merged=merged(lo, hi))
    out["right"] = alert_outcomes(a, b.events, 12).to_numpy()
    # The range shown in the app: how far the stated chance was off in earlier years (split conformal, 90%).
    misses = yearly_misses(learn_only_bench, b.y, b.year)
    misses = misses[misses["year"] >= 2018]                     # 2016 and 2017 had no earlier year to learn from
    width = {yr: conformal_width(misses.loc[misses["year"] <= max(yr - 2, 2019), "miss"].to_numpy()) for yr in np.unique(year)}
    out["width"] = [width[yr] for yr in year]
    out["range_low"], out["range_high"] = (out["chance"] - out["width"]).clip(0, 1), (out["chance"] + out["width"]).clip(0, 1)
    out.to_parquet(b.out / "alert_chance.parquet", index=False)
    rows = []
    for yr in range(2021, 2026):
        past, now = misses[misses["year"] <= yr - 2], misses[misses["year"] == yr]
        w = conformal_width(past["miss"].to_numpy())
        rows.append({"year": yr, "width": w, "past_groups": len(past), "groups_inside": (now["miss"] <= w).mean(), "largest_miss": now["miss"].max()})
    b.save(pd.DataFrame(rows), "conformal_check")
    misses.to_csv(b.out / "yearly_misses.csv", index=False)

    rng = np.random.default_rng(b.cfg["seed"])
    test = rng.choice(np.flatnonzero(b.period == "test"), 2000, replace=False)
    t_lo, t_hi = np.empty(len(test)), np.empty(len(test))
    for yr in np.unique(b.year[test]):
        i = b.year[test] == yr
        learn = b.year <= yr - 2
        t_lo[i], t_hi[i] = venn_abers(b.score["risk"][learn], b.y[learn], b.score["risk"][test][i])
    check = pd.DataFrame({"low": t_lo, "high": t_hi, "chance": learn_only_bench[test], "y": b.y[test]})
    check["group"] = pd.qcut(check["chance"].rank(method="first"), 5, labels=False)
    g = check.groupby("group").agg(stated=("chance", "mean"), low=("low", "mean"), high=("high", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    g["observed_low"], g["observed_high"] = zip(*[bootstrap_ci(check.loc[check["group"] == k, "y"].to_numpy(), n=2000) for k in g["group"]])
    g["inside"] = (g["observed"] >= g["low"] - 1e-9) & (g["observed"] <= g["high"] + 1e-9)
    b.save(g, "ranges_check")
    judged = out[(out["alert_date"] >= "2022-01-01") & (out["alert_date"] <= b.cfg["split"]["test_end"])]
    w = judged.assign(group=pd.qcut(judged["chance"].rank(method="first"), 4, labels=["lowest", "low", "high", "highest"]))
    w = w.groupby("group", observed=True).agg(stated=("chance", "mean"), observed=("right", "mean"), warnings=("right", "size"),
                                                width=("high", lambda x: (x - judged.loc[x.index, "low"]).mean())).reset_index()
    b.save(w, "warnings_check")


def why(b: Bench) -> None:
    """P4.3: SHAP reasons per warning, and how the learned ranking differs from the fixed weights of the simple score."""
    import shap
    a = b.alerts
    t = b.series.months.get_indexer(pd.PeriodIndex(a["alert_month"], freq="M"))
    year = np.array([b.series.months[i].year for i in t])
    rows, reasons = [], []
    for yr in np.unique(year):
        i = np.flatnonzero(year == yr)
        x = b.builder.rows(a["series_id"].to_numpy()[i], t[i], False)
        sv = shap.TreeExplainer(b.models[yr]).shap_values(x)
        sv = sv[1] if isinstance(sv, list) else sv
        for r, k in enumerate(i):
            order = np.argsort(-np.abs(sv[r]))[:3]
            reasons.append({"alert_id": a["alert_id"].iat[k], **{f"why_{n + 1}": describe_reason(x.columns[j], x.iat[r, j], sv[r, j], a["component_group"].iat[k])
                                                                 for n, j in enumerate(order)}})
    reasons = pd.DataFrame(reasons)
    reasons.to_parquet(b.out / "alert_reasons.parquet", index=False)

    test = np.flatnonzero(b.period == "test")
    for yr in np.unique(b.year[test]):
        i = test[b.year[test] == yr]
        x = b.builder.rows(b.s[i], b.t[i], False)
        sv = shap.TreeExplainer(b.models[yr]).shap_values(x)
        sv = sv[1] if isinstance(sv, list) else sv
        rows.append(pd.DataFrame(np.abs(sv), columns=x.columns).mean())
    imp = pd.concat(rows, axis=1).mean(axis=1)
    imp = (100 * imp / imp.sum()).sort_values(ascending=False).rename("share_of_effect").reset_index().rename(columns={"index": "fact"})
    imp["plain"] = imp["fact"].map(WORDS)
    rule = {"severe_share": 40, "complaints_12m": 30, "growth": 30}
    imp["simple_score_weight"] = imp["fact"].map(rule).fillna(0)
    b.save(imp, "shap_importance")

    i = b.period == "test"
    from scipy.stats import spearmanr
    p = pd.DataFrame({"m": b.month[i], "risk": b.score["risk"][i], "rule": b.score["rule"][i]})
    overlap = p.groupby("m").apply(lambda d: len(set(d.nlargest(K, "risk").index) & set(d.nlargest(K, "rule").index)) / K, include_groups=False)
    b.save(pd.DataFrame([{"rank_correlation": spearmanr(p["risk"], p["rule"]).statistic, "same_top_20": overlap.mean()}]), "agreement")


PLAIN = {"complaints_3m": "{v:,.0f} complaints in the last 3 months", "complaints_12m": "{v:,.0f} complaints in the last 12 months",
         "vehicle_complaints_12m": "{v:,.0f} complaints about this car in 12 months, about any part", "share_of_vehicle": "{v:.0%} of this car's complaints are about it",
         "lift_vs_other_vehicles": "{v:,.1f} times as common as on other cars", "disproportionality": "unusual for this car (score {v:,.0f} of 300)",
         "growth": "growth score {v:,.1f}", "severe_12m": "{v:,.0f} complaints with a crash, fire or injury", "severe_share": "{v:.0%} with a crash, fire or injury",
         "complaints_ever": "{v:,.0f} complaints about this problem since 2013", "vehicle_age": "the car is about {v:,.0f} years old",
         "months_since_first": "first complaint {v:,.0f} months ago", "vehicles_with_issue": "{v:,.0f} other cars with the same problem right now"}


def describe_reason(fact: str, value, effect: float, component: str) -> str:
    """'Raises: the car is about 9 years old'. Raises or lowers the chance compared with an average possible warning."""
    if fact == "component":
        what = f"the component ({component})"
    elif fact == "vehicle_age":
        what = "the car is new (up to a year old)" if value <= 1 else f"the car is about {value:,.0f} years old"
    else:
        what = PLAIN[fact].format(v=value)
    return f"{'Raises' if effect > 0 else 'Lowers'}: {what}"


def costs(b: Bench) -> None:
    """P4.5: warn when the chance is above a threshold set by the cost of a false alarm against a missed recall."""
    method = chosen_method(b)
    chance = np.full(b.scores.shape, np.nan)
    chance[b.s, b.t] = walk_forward_calibrate(b.score["risk"], b.y, b.year, method, first=2016)
    chance[:, b.series.months.year < 2017] = np.nan
    rows = []
    for thr in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40):
        raised = shared_alerts([(chance, b.ok & (chance >= thr), 10 ** 6)], b.cfg["detection"]["cooldown_months"], b.series.group)
        alerts = alert_table(b.series, raised > 0, np.nan_to_num(chance))
        for period in ("dev", "test"):
            r = evaluate(alerts, b.tables["recalls"], b.rec, b.events, b.cfg, period)
            rows.append({"threshold": thr, "period": period, "warnings_per_month": r["alerts_per_month"], "false_alarms": r["alerts"] * r["false_alarm_rate"],
                         "right": 1 - r["false_alarm_rate"], "recalls": r["recalls"], "caught": r["coverage"], "missed_recalls": r["recalls"] - r["early"]})
    for period in ("dev", "test"):
        r = evaluate(b.alerts, b.tables["recalls"], b.rec, b.events, b.cfg, period)
        rows.append({"threshold": np.nan, "period": period, "warnings_per_month": r["alerts_per_month"], "false_alarms": r["alerts"] * r["false_alarm_rate"],
                     "right": 1 - r["false_alarm_rate"], "recalls": r["recalls"], "caught": r["coverage"], "missed_recalls": r["recalls"] - r["early"]})
    grid = pd.DataFrame(rows)
    b.save(grid, "cost_grid")
    best = []
    for ratio in (5, 10, 20, 50):
        g = grid.assign(cost=grid["false_alarms"] + ratio * grid["missed_recalls"])
        dev = g[(g["period"] == "dev") & g["threshold"].notna()]
        thr = dev.loc[dev["cost"].idxmin(), "threshold"]
        test = g[(g["period"] == "test")]
        chosen, fixed = test[test["threshold"] == thr].iloc[0], test[test["threshold"].isna()].iloc[0]
        best.append({"miss_costs_as_much_as_false_alarms": ratio, "threshold_chosen_on_dev": thr, "warnings_per_month": chosen["warnings_per_month"],
                     "right": chosen["right"], "caught": chosen["caught"], "cost": chosen["cost"], "cost_of_20_a_month": fixed["cost"]})
    b.save(pd.DataFrame(best), "cost_thresholds")


def sisters(b: Bench) -> None:
    """P4.8: warnings about the same issue on models that share parts (named together in earlier recalls)."""
    a = b.alerts.copy()
    a["right"] = alert_outcomes(a, b.events, 12).to_numpy()
    before = related_warnings(a, b.tables["recalls"], 6, only_before=True)
    a["sister_before"] = a["alert_id"].isin(before["alert_id"])
    rows = []
    for period, lo, hi in (("dev", "2017-01-01", "2020-12-31"), ("test", "2022-01-01", b.cfg["split"]["test_end"])):
        p = a[a["alert_date"].between(lo, hi)]
        for has, part in p.groupby("sister_before"):
            lo_, hi_ = bootstrap_ci(part["right"].to_numpy().astype(float), n=2000)
            rows.append({"period": period, "sister_warning_before": has, "warnings": len(part), "right": part["right"].mean(), "low": lo_, "high": hi_})
    b.save(pd.DataFrame(rows), "sisters")
    shown = related_warnings(a, b.tables["recalls"], 6)
    shown = shown.merge(a[["alert_id", "make", "model", "year_group", "alert_month"]].rename(columns=lambda c: c if c == "alert_id" else f"{c}_x"), on="alert_id")
    shown = shown.merge(a[["alert_id", "make", "model", "year_group", "alert_month"]].rename(columns={"alert_id": "alert_id_other"}), on="alert_id_other")
    shown[["alert_id", "alert_id_other", "make", "model", "year_group", "alert_month"]].to_parquet(b.out / "alert_sisters.parquet", index=False)
    log.info("%d warnings have a related warning on a sister model (within 6 months)", shown["alert_id"].nunique())


STEPS = {"rank": rank, "calibrate": calibrate, "ranges": ranges, "why": why, "costs": costs, "sisters": sisters}


def main() -> None:
    chosen, start = sys.argv[1:] or list(STEPS), time.time()
    b = Bench(load_config())
    for name in chosen:
        log.info("=== %s ===", name)
        STEPS[name](b)
    log.info("Done in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
