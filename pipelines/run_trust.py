"""Pro phase 1: are the results luck? Sensitivity, years, ablation, investigations, planted defects, bias.

Run run_evaluation.py first. From the project root:  python pipelines/run_trust.py
Nothing here changes the method: all settings stay as they were fixed on 2017-2021.
"""
import copy
import sys
import time

import numpy as np
import pandas as pd
from run_detection import raise_alerts, score_monitor

from recallradar.alerts.alert_rules import top_alerts
from recallradar.alerts.risk_model import FeatureBuilder, apply_models
from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.evaluation.injection import choose_sites, found_after, plant
from recallradar.evaluation.lead_time import alert_outcomes, earlier_step, recall_outcomes
from recallradar.evaluation.metrics import bootstrap_ci, cluster_bootstrap_ci, holm, mcnemar
from recallradar.timeseries.build_series import build_series, usable
from recallradar.timeseries.detectors import (
    poisson_score,
    ratio_score,
    rolling_sum,
    window_poisson_score,
)
from recallradar.timeseries.issue_series import build_monitor, official_series
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_trust")
MAIN, OFFICIAL, POISSON, COUNT, RANDOM = ("Main method", "Official component + learned ranking", "Poisson test", "Count rule", "Random")
PARTS = {"crash, fire and injury flags": ("severe_12m", "severe_share"),
         "growth and comparison with other cars": ("growth", "disproportionality", "lift_vs_other_vehicles"),
         "vehicle age and total complaints": ("vehicle_age", "vehicle_complaints_12m", "share_of_vehicle"),
         "component name": ("component",)}
BASE_RATES = ("complaints_3m", "complaints_12m", "share_of_vehicle", "lift_vs_other_vehicles", "disproportionality", "growth", "severe_12m",
              "severe_share", "complaints_ever", "months_since_first", "vehicles_with_issue")


class Setup:
    """Series, scores and alerts of every compared method for one configuration."""

    def __init__(self, tables: dict, cfg: dict):
        self.tables, self.cfg = tables, cfg
        self.monitor, self.official = build_monitor(tables["complaints"], cfg), official_series(tables["complaints"], cfg)
        self.score()

    def score(self) -> None:
        m, self.pairs = self.monitor, {}
        self.s_main, self.b_main, self.models_main = score_monitor(m.series, m.vehicle, self.tables, self.cfg)
        self.s_off, self.b_off, self.models_off = score_monitor(self.official, m.vehicle, self.tables, self.cfg)
        self.pairs = {"issues": event_pairs(self.tables, m.series.keys, self.cfg), "official": event_pairs(self.tables, self.official.keys, self.cfg)}

    def from_start(self, score: np.ndarray) -> np.ndarray:
        score = score.astype(float).copy()
        score[:, :self.official.months.get_loc(pd.Period(f"{self.cfg['detection']['first_year']}-01", "M"))] = np.nan
        return score

    def alerts(self, cfg: dict) -> dict[str, tuple[pd.DataFrame, str]]:
        base = (cfg["detection"]["baseline_months"], cfg["detection"]["expected_floor"])
        off, iss = self.official, self.monitor.series
        rnd = np.random.default_rng(cfg["seed"]).random(iss.counts.shape)
        return {MAIN: (raise_alerts(iss, self.s_main, self.b_main, cfg), "issues"),
                OFFICIAL: (raise_alerts(off, self.s_off, self.b_off, cfg), "official"),
                POISSON: (raise_alerts(off, self.from_start(poisson_score(off.counts, *base)), self.b_off, cfg), "official"),
                COUNT: (raise_alerts(off, self.from_start(ratio_score(off.counts, *base)), self.b_off, cfg), "official"),
                RANDOM: (raise_alerts(iss, self.from_start(rnd), self.b_main, cfg), "issues")}

    def only_new(self, alerts: pd.DataFrame, kind: str) -> pd.DataFrame:
        return alerts[earlier_step(alerts, self.pairs[kind][1]).isna()]

    def caught(self, alerts: pd.DataFrame, kind: str, events: pd.DataFrame, months: int = 12) -> pd.Series:
        """True per event (recall or investigation) with a warning in the months before it."""
        out = recall_outcomes(events, self.pairs[kind][1], alerts, months, 12).set_index("campaign_no")
        return out["outcome"].eq("early")


def changed(cfg: dict, section: str, key: str, value) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg[section][key] = value
    return cfg


def row(setup: Setup, cfg: dict, events: pd.DataFrame, months: int = 12) -> dict:
    """Coverage and share of right warnings of all methods, and the lead of the main method."""
    lo, hi = (pd.Timestamp(cfg["split"][k]) for k in ("test_start", "test_end"))
    out, caught = {}, {}
    for name, (a, kind) in setup.alerts(cfg).items():
        caught[name] = setup.caught(a, kind, events, months)
        judged = a[a["alert_date"].between(lo, hi)]
        out[f"{name}: caught"], out[f"{name}: right"] = caught[name].mean(), alert_outcomes(judged, setup.pairs[kind][1], months).mean()
        out[f"{name}: caught by new"] = setup.caught(setup.only_new(a, kind), kind, events, months).mean()
    best = max((POISSON, COUNT), key=lambda n: caught[n].mean())
    diff = caught[MAIN].astype(int) - caught[best].astype(int)
    low, high = bootstrap_ci(diff, n=1000)
    c_low, c_high = bootstrap_ci(caught[MAIN], n=1000)
    return {"main": caught[MAIN].mean(), "main_low": c_low, "main_high": c_high, "best_simple": caught[best].mean(), "lead": diff.mean(),
            "lead_low": low, "lead_high": high, **out}


def sensitivity(base: Setup, tables: dict, cfg: dict, events: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(what: str, value, setup: Setup, c: dict, months: int = 12) -> None:
        rows.append({"setting": what, "value": str(value), **row(setup, c, events, months)})
        r = rows[-1]
        log.info("%-28s %-5s main %.1f%% | best simple %.1f%% | lead %+.1f (%.1f to %.1f)", what, value, 100 * r["main"], 100 * r["best_simple"],
                 100 * r["lead"], 100 * r["lead_low"], 100 * r["lead_high"])

    add("as used", "-", base, cfg)
    for v in (10, 15, 30, 50):
        add("warnings per month", v, base, changed(cfg, "evaluation", "alerts_per_month", v))
    for v in (6, 18):
        add("quiet months after a warning", v, base, changed(cfg, "detection", "cooldown_months", v))
    for v in (6, 9):
        add("months a warning may be early", v, base, cfg, v)
    for v in (2, 5):
        c, s = changed(cfg, "detection", "min_recent", v), copy.copy(base)
        s.cfg = c
        s.score()
        add("minimum complaints", v, s, c)
    for v in (2, 8):
        c = changed(cfg, "series", "year_bin", v)
        add("model years per group", v, Setup(tables, c), c)
    for v in (1, 2, 3):
        s = copy.copy(base)
        s.cfg = {**cfg, "seed": v}
        s.score()
        add("random seed of the model", v, s, s.cfg)
    return pd.DataFrame(rows)


def by_year(base: Setup, cfg: dict, recalls: pd.DataFrame) -> pd.DataFrame:
    """Each year is scored by a model trained only on earlier years."""
    alerts, rows = base.alerts(cfg), []
    for year in range(2018, 2027):
        r = recalls[recalls["recall_date"].dt.year == year]
        for name, (a, kind) in alerts.items():
            for which, use in (("all", a), ("new", base.only_new(a, kind))):
                v = base.caught(use, kind, r)
                low, high = bootstrap_ci(v, n=1000)
                rows.append({"year": year, "method": name, "warnings": which, "recalls": len(v), "caught": v.mean(), "low": low, "high": high})
    return pd.DataFrame(rows)


def ablation(base: Setup, tables: dict, cfg: dict, events: pd.DataFrame) -> pd.DataFrame:
    m, rows, lo, hi = base.monitor, [], *(pd.Timestamp(cfg["split"][k]) for k in ("test_start", "test_end"))
    full = {}

    def add(kind: str, name: str, a: pd.DataFrame, pairs) -> None:
        early = recall_outcomes(events, pairs[0], a, 12, 12).set_index("campaign_no")["outcome"].eq("early")
        new = recall_outcomes(events, pairs[0], a[earlier_step(a, pairs[1]).isna()], 12, 12)["outcome"].eq("early").mean()
        full.setdefault(kind, early)
        diff = early.astype(int) - full[kind].astype(int)
        (low, high), (d_low, d_high) = bootstrap_ci(early), bootstrap_ci(diff)
        rows.append({"method": kind, "without": name, "caught": early.mean(), "low": low, "high": high, "change": diff.mean(), "change_low": d_low,
                     "change_high": d_high, "right": alert_outcomes(a[a["alert_date"].between(lo, hi)], pairs[1]).mean(), "caught_by_new": new})
        log.info("%-38s without %-40s caught %.1f%% (%+.1f)", kind, name, 100 * early.mean(), 100 * diff.mean())

    for kind, series, key in ((MAIN, m.series, "issues"), (OFFICIAL, base.official, "official")):
        for name, drop in {"nothing (full method)": (), **PARTS, "everything but component, age and total complaints": BASE_RATES}.items():
            s, b, _ = score_monitor(series, m.vehicle, tables, cfg, drop=drop)
            add(kind, name, raise_alerts(series, s, b, cfg), base.pairs[key])
    # Copies and recall letters are filtered before the series are built. Only the official labels can
    # show the effect without clustering everything again.
    for name, flag in (("removing copied complaints", "is_duplicate"), ("removing recall letters", "is_recall_notice")):
        everything = tables["complaints"].assign(**{flag: False})
        off, vehicle = official_series(everything, cfg), build_series(usable(everything).assign(all="all"), "all", cfg)
        s, b, _ = score_monitor(off, vehicle, tables, cfg)
        add(OFFICIAL, name, raise_alerts(off, s, b, cfg), event_pairs(tables, off.keys, cfg))
    return pd.DataFrame(rows)


def planted(base: Setup, cfg: dict, levels=(0, 1, 2, 3, 5, 10), runs: int = 6, duration: int = 6) -> pd.DataFrame:
    """36 defects per run, one starting each month of 2022-2024. `level` = extra complaints a month."""
    m, off, d = base.monitor, base.official, cfg["detection"]
    none = pd.DataFrame({"series_id": [], "event_date": pd.to_datetime([])})
    use = m.complaints
    p_severe = float((use["crash"] | use["fire"] | use["injured"].gt(0) | use["deaths"].gt(0)).mean())
    start = off.months.get_loc(pd.Period("2021-01", "M"))
    rows = []
    for run in range(runs):
        rng = np.random.default_rng(cfg["seed"] + run)
        site = choose_sites(m.series, m.vehicle, off, "2022-01", "2024-12", rng)
        for level in levels:
            extra = rng.poisson(level, (len(site), duration))
            severe = rng.binomial(extra, p_severe)
            t = site["start"].to_numpy()
            vehicle = plant(m.vehicle, site["vehicle_id"].to_numpy(), t, extra, severe)
            for kind, series, col, models in (("issues", m.series, "series_id", base.models_main), ("official", off, "official_id", base.models_off)):
                p = plant(series, site[col].to_numpy(), t, extra, severe)
                b = FeatureBuilder(p, vehicle, none, none)
                learned = apply_models(b, p, {y: k for y, k in models.items() if y >= 2021}, d["min_recent"])
                scores = {(MAIN if kind == "issues" else OFFICIAL): learned}
                if kind == "issues":
                    scores["Issues + growth"] = window_poisson_score(p.counts, 3)
                    scores[RANDOM] = rng.random(p.counts.shape)
                else:
                    scores[POISSON] = poisson_score(p.counts, d["baseline_months"], d["expected_floor"])
                for name, s in scores.items():
                    s = s.astype(float)
                    s[:, :start] = np.nan
                    raised = top_alerts(s, b.recent >= d["min_recent"], cfg["evaluation"]["alerts_per_month"], d["cooldown_months"], p.group)
                    delay = found_after(raised, site[col].to_numpy(), t)
                    rows += [{"run": run, "extra_per_month": level, "method": name, "delay": x} for x in delay]
        log.info("planted defects: run %d of %d done", run + 1, runs)
    r = pd.DataFrame(rows).assign(found=lambda x: x["delay"].notna())
    g = r.groupby(["method", "extra_per_month"])
    ci = g["found"].apply(bootstrap_ci)
    return g.agg(defects=("found", "size"), found=("found", "mean"), median_months=("delay", "median")).assign(
        low=ci.str[0], high=ci.str[1]).reset_index()


def bias(base: Setup, cfg: dict, recalls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Do cars with few complaints get fewer warnings? Makes are only summarised, never listed."""
    lo, hi = (pd.Timestamp(cfg["split"][k]) for k in ("test_start", "test_end"))
    a, kind = base.alerts(cfg)[MAIN]
    off, pairs = base.official, base.pairs["official"][0]
    caught = base.caught(a, kind, recalls)
    end = off.months.get_indexer(pairs["event_date"].dt.to_period("M"))
    r12 = rolling_sum(off.counts, 12)
    n = pd.Series(np.where(end > 0, r12[pairs["series_id"], np.maximum(end - 1, 0)], 0)).groupby(pairs["event_id"].to_numpy()).max()
    band = pd.cut(caught.index.to_series().map(n).fillna(0), [-1, 0, 2, 4, 9, 29, 1e9], labels=["0", "1-2", "3-4", "5-9", "10-29", "30 or more"])
    g = caught.groupby(pd.Categorical(band, categories=band.cat.categories, ordered=True), observed=True)
    ci = g.apply(bootstrap_ci)
    volume = g.agg(recalls="size", caught="mean").assign(low=ci.str[0], high=ci.str[1]).rename_axis("complaints_before").reset_index()

    t = a[a["alert_date"].between(lo, hi)]
    use = base.monitor.complaints
    use = use[use["received_date"].between(lo, hi)]
    ex = use.assign(c=use["component_groups"].str.split("|")).explode("c")
    rec = recalls.drop_duplicates("campaign_no").assign(c=lambda d: d["component_groups"].str.split("|")).explode("c")
    comp = pd.DataFrame({"complaints": ex["c"].value_counts(), "warnings": t["component_group"].value_counts(), "recalls": rec["c"].value_counts(),
                         "recalls_caught": rec.assign(k=rec["campaign_no"].map(caught)).groupby("c")["k"].mean()}).fillna({"warnings": 0})
    comp = comp[comp["recalls"] >= 20].drop(index="Other", errors="ignore").rename_axis("component").reset_index()

    rm = recalls.drop_duplicates(["campaign_no", "make"])
    makes = pd.DataFrame({"complaints": use["make"].value_counts(), "warnings": t["make"].value_counts(), "recalls": rm["make"].value_counts(),
                          "caught": rm.assign(k=rm["campaign_no"].map(caught)).groupby("make")["k"].sum()}).fillna(0)
    makes["third"] = pd.qcut(makes["complaints"], 3, labels=["fewest complaints", "middle", "most complaints"])
    thirds = makes.groupby("third", observed=True).agg(makes=("complaints", "size"), complaints=("complaints", "sum"), warnings=("warnings", "sum"),
                                                       recalls=("recalls", "sum"), caught=("caught", "sum")).reset_index()
    thirds["warnings_per_1000_complaints"] = 1000 * thirds["warnings"] / thirds["complaints"]
    thirds["recalls_caught"] = thirds["caught"] / thirds["recalls"]
    log.info("Rank correlation over makes: warnings and complaints %.2f, share of recalls caught and complaints %.2f",
             makes["warnings"].corr(makes["complaints"], method="spearman"), (makes["caught"] / makes["recalls"]).corr(makes["complaints"], method="spearman"))
    return volume, comp, thirds


def investigations(base: Setup, cfg: dict, events: pd.DataFrame) -> pd.DataFrame:
    rows, runs = [], cfg["evaluation"]["chance_runs"]
    for name, (a, kind) in base.alerts(cfg).items():
        if name == RANDOM:
            continue
        for which, use in (("all", a), ("new", base.only_new(a, kind))):
            out = recall_outcomes(events, base.pairs[kind][1], use, 12, 12)
            early = out["outcome"].eq("early")
            low, high = bootstrap_ci(early)
            rows.append({"method": name, "warnings": which, "investigations": len(out), "early": int(early.sum()), "late": int(out["outcome"].eq("late").sum()),
                         "caught": early.mean(), "low": low, "high": high, "median_lead_weeks": out.loc[early, "lead_weeks"].median()})
    # Chance differs a lot between draws when there are only 124 investigations. The range is the spread of the draws.
    draws = []
    for seed in range(runs):
        for kind, name, series, builder in (("issues", "Random: issues", base.monitor.series, base.b_main), ("official", "Random: official component", base.official, base.b_off)):
            a = raise_alerts(series, base.from_start(np.random.default_rng(seed).random(series.counts.shape)), builder, cfg)
            for which, use in (("all", a), ("new", base.only_new(a, kind))):
                draws.append({"method": name, "warnings": which, "caught": base.caught(use, kind, events).mean()})
    g = pd.DataFrame(draws).groupby(["method", "warnings"])["caught"]
    chance = g.agg(caught="mean", low=lambda s: s.quantile(0.025), high=lambda s: s.quantile(0.975)).reset_index()
    return pd.concat([pd.DataFrame(rows), chance.assign(investigations=len(events.drop_duplicates("campaign_no")))], ignore_index=True)


def significance(base: Setup, cfg: dict, recalls: pd.DataFrame) -> pd.DataFrame:
    alerts, rows = base.alerts(cfg), []
    make = recalls.drop_duplicates("campaign_no").set_index("campaign_no")["make"]
    for which in ("all", "new"):
        c = {n: base.caught(a if which == "all" else base.only_new(a, k), k, recalls) for n, (a, k) in alerts.items()}
        for n in (OFFICIAL, POISSON, COUNT, RANDOM):
            a, b, p = mcnemar(c[MAIN], c[n])
            diff = c[MAIN].astype(int) - c[n].astype(int)
            (low, high), (m_low, m_high) = bootstrap_ci(diff, n=2000), cluster_bootstrap_ci(diff, make.reindex(diff.index))
            rows.append({"warnings": which, "compared_with": n, "extra": diff.mean(), "low": low, "high": high, "low_by_make": m_low, "high_by_make": m_high,
                         "only_main": a, "only_other": b, "p": p})
    out = pd.DataFrame(rows)
    return out.assign(p_corrected=holm(out["p"]))


def main() -> None:
    cfg, begin = load_config(), time.time()
    folder = resolve(cfg["paths"]["processed"]) / "trust"
    folder.mkdir(exist_ok=True)
    tables = load_tables(cfg)
    lo, hi = (pd.Timestamp(cfg["split"][k]) for k in ("test_start", "test_end"))
    recalls = tables["recalls"]
    test = recalls[recalls["recall_date"].between(lo, hi)]
    inv = tables["investigations"].drop(columns="campaign_no").rename(columns={"investigation_id": "campaign_no", "open_date": "recall_date"})
    base = Setup(tables, cfg)

    def save(name: str, df: pd.DataFrame) -> None:
        df.to_csv(folder / f"{name}.csv", index=False)
        log.info("%s\n%s", name.upper(), df.round(3).to_string(index=False))

    steps = {"investigations": lambda: investigations(base, cfg, inv[inv["recall_date"].between(lo, hi)]),
             "significance": lambda: significance(base, cfg, test), "by_year": lambda: by_year(base, cfg, recalls),
             "bias": lambda: bias(base, cfg, test), "planted": lambda: planted(base, cfg),
             "ablation": lambda: ablation(base, tables, cfg, test), "sensitivity": lambda: sensitivity(base, tables, cfg, test)}
    for name in sys.argv[1:] or steps:                   # python pipelines/run_trust.py planted bias
        result = steps[name]()
        if name == "bias":
            for part, df in zip(("volume", "component", "makes"), result):
                save(f"bias_{part}", df)
        else:
            save(name, result)
    log.info("Finished in %.0f s", time.time() - begin)


if __name__ == "__main__":
    main()
