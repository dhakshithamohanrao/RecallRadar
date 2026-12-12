"""Pro phase 2: fewer false alarms and no blind eye for new problems.

Run from the project root:  python pipelines/run_smarter.py            (steps in order)
                            python pipelines/run_smarter.py publicity  (one step)
Every choice is made on alerts of 2017-2021 (step "choose") and stored; step "final" scores 2022-2025 once.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from run_trust import Setup

from recallradar.alerts.alert_rules import alert_table, known_problem, passes_fdr, shared_alerts
from recallradar.alerts.risk_model import FeatureBuilder, apply_models
from recallradar.evaluation.baselines import evaluate
from recallradar.evaluation.data import load_tables
from recallradar.evaluation.injection import choose_sites, found_after, plant
from recallradar.evaluation.lead_time import alert_outcomes, earlier_step, recall_outcomes
from recallradar.evaluation.metrics import bootstrap_ci, holm, mcnemar
from recallradar.timeseries.detectors import (
    change_point_score,
    dispersion,
    negbin_score,
    poisson_score,
    pooled_score,
    rolling_sum,
    window_poisson_score,
)
from recallradar.timeseries.exposure import (
    exposure_ratio,
    recent_and_before,
    seasonal_factor,
    vehicle_rows,
)
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_smarter")
PLACES = (0, 3, 5, 8, 10, 12, 15, 20)


def growth_scores(series, vehicle, names=None) -> dict[str, np.ndarray]:
    """Every growth detector on the same three-month window."""
    recent, before = recent_and_before(series.counts)
    exposure, season = exposure_ratio(series, vehicle), seasonal_factor(series)
    normal, year = before / 4, np.array([m.year for m in series.months])
    code = pd.factorize(series.keys["component_group"])[0]
    flat = np.full(recent.shape, 1e6)                              # a huge size parameter turns it into the Poisson test

    def usual():
        """Complaints per month that the same failure on other cars suggests, on the history before the window."""
        v = vehicle_rows(series, vehicle)
        all12, mine = recent_and_before(vehicle.counts)[1], pd.factorize(series.keys["issue_id"])[0]
        total = np.zeros((mine.max() + 1, recent.shape[1]))
        np.add.at(total, mine, np.nan_to_num(before))
        return all12[v] * (total[mine] - before) / np.maximum(np.nansum(all12, axis=0) - all12[v], 1) / 12

    def nb(expected):
        return negbin_score(recent, expected, dispersion(recent, expected, code, year))

    make = {"Poisson (as before)": lambda: window_poisson_score(series.counts, 3),
            "+ exposure": lambda: negbin_score(recent, normal * exposure, flat),
            "+ season": lambda: negbin_score(recent, normal * season, flat),
            "+ exposure and season": lambda: negbin_score(recent, normal * exposure * season, flat),
            "Negative binomial": lambda: nb(normal),
            "Negative binomial + exposure and season": lambda: nb(normal * exposure * season),
            "Pooled with similar cars": lambda: pooled_score(recent, before, usual(), 3 * exposure * season),
            "Change point": lambda: change_point_score(series.counts)}
    return {n: f() for n, f in make.items() if names is None or n in names}


class Lab:
    """Alerts of any mix of rankings, graded on one period."""

    def __init__(self, tables: dict, cfg: dict):
        self.cfg, self.tables, self.base = cfg, tables, Setup(tables, cfg)
        m = self.base.monitor
        self.series, self.vehicle, self.official = m.series, m.vehicle, self.base.official
        self.first = self.series.months.get_loc(pd.Period(f"{cfg['detection']['first_year']}-01", "M"))
        self.known = {"issues": known_problem(self.series, self.base.pairs["issues"][1]), "official": known_problem(self.official, self.base.pairs["official"][1])}
        self.enough = {"issues": self.after(rolling_sum(self.series.counts, 3) >= 3), "official": self.after(rolling_sum(self.official.counts, 3) >= 3)}

    def after(self, eligible: np.ndarray) -> np.ndarray:
        eligible = eligible.copy()
        eligible[:, :self.first] = False
        return eligible

    def alerts(self, lists: list, kind: str = "issues", budget: int = 20, skip_known: bool = True) -> pd.DataFrame:
        """lists: (score, eligible or None, places). The last list takes what is left of the budget."""
        series = self.series if kind == "issues" else self.official
        ok = self.enough[kind] & ~self.known[kind] if skip_known else self.enough[kind]
        head = [(s, ok if e is None else ok & e, n) for s, e, n in lists[:-1]]
        s, e, _ = lists[-1]
        raised = shared_alerts([*head, (s, ok if e is None else ok & e, budget - sum(n for _, _, n in head))], self.cfg["detection"]["cooldown_months"], series.group)
        a = alert_table(series, raised > 0, np.nan_to_num(s))
        return a.assign(source=raised[a["series_id"], series.months.get_indexer(pd.PeriodIndex(a["alert_month"], freq="M"))])

    def grade(self, alerts: pd.DataFrame, period: str, kind: str = "issues") -> dict:
        pairs = self.base.pairs[kind]
        new = alerts[earlier_step(alerts, pairs[1]).isna()]
        a, n = (evaluate(x, self.tables["recalls"], *pairs, self.cfg, period) for x in (alerts, new))
        return {"warnings": a["alerts"], "new_warnings": n["alerts"], "right": 1 - a["false_alarm_rate"], "caught": a["coverage"],
                "new_right": 1 - n["false_alarm_rate"], "new_caught": n["coverage"], "lead_weeks": n["median_lead_weeks"]}

    def caught(self, alerts: pd.DataFrame, kind: str, recalls: pd.DataFrame) -> pd.Series:
        """Per recall: was there a warning before it that was news at the time?"""
        pairs = self.base.pairs[kind]
        new = alerts[earlier_step(alerts, pairs[1]).isna()]
        return recall_outcomes(recalls, pairs[0], new, 12, 12).set_index("campaign_no")["outcome"].eq("early")

    def recalls(self, period: str) -> pd.DataFrame:
        s, r = self.cfg["split"], self.tables["recalls"]
        lo = s["dev_alerts_from"] if period == "dev" else s["test_start"]
        return r[r["recall_date"].between(lo, s[f"{period}_end"])]


def planted(lab: Lab, mixes: dict, period: str, level: int = 5, runs: int = 4, names=None) -> pd.DataFrame:
    """Share of planted defects that a mix of rankings finds. mixes: name -> function(learned, growth dict) -> lists."""
    span, years = (("2018-01", "2020-12"), range(2017, 2022)) if period == "dev" else (("2022-01", "2024-12"), range(2021, 2026))
    none = pd.DataFrame({"series_id": [], "event_date": pd.to_datetime([])})
    m, rows = lab.series, []
    ok_months = np.array([y.year in years for y in m.months])
    for run in range(runs):
        rng = np.random.default_rng(lab.cfg["seed"] + run)
        site = choose_sites(m, lab.vehicle, lab.official, *span, rng)
        r, t = site["series_id"].to_numpy(), site["start"].to_numpy()
        extra = rng.poisson(level, (len(site), 6))
        severe = rng.binomial(extra, 0.08)
        v, p = plant(lab.vehicle, site["vehicle_id"].to_numpy(), t, extra, severe), plant(m, r, t, extra, severe)
        learned = apply_models(FeatureBuilder(p, v, none, none), p, {y: k for y, k in lab.base.models_main.items() if y in years}, 3)
        growth = growth_scores(p, v, names)
        for name, mix in mixes.items():
            lists = mix(learned, growth)
            enough = (rolling_sum(p.counts, 3) >= 3) & ok_months
            enough = enough if name == "Version 1" else enough & ~lab.known["issues"]
            lists = [(s, enough if e is None else enough & e, n) for s, e, n in lists]
            delay = found_after(shared_alerts(lists, 12, p.group) > 0, r, t)
            rows += [{"mix": name, "delay": d} for d in delay]
    g = pd.DataFrame(rows).assign(found=lambda d: d["delay"].notna()).groupby("mix")
    ci = g["found"].apply(bootstrap_ci)
    return g.agg(planted=("found", "size"), planted_found=("found", "mean"), planted_months=("delay", "median")).assign(planted_low=ci.str[0], planted_high=ci.str[1])


def mixer(detector: str | None, places: int, fdr: bool = False):
    """lists for shared_alerts: `places` for the growth detector, the rest for the learned ranking."""
    def mix(learned, growth, budget: int = 20):
        if detector is None or places == 0:
            return [(learned, None, budget)]
        g = growth[detector]
        return [(g, passes_fdr(g, np.isfinite(g) & (g > 0)) if fdr else None, places), (learned, None, budget - places)]
    return mix


def choose(lab: Lab, folder) -> dict:
    """Take the detector that finds most recalls on its own on dev (new warnings only), then the number of places with which the mix
    catches most recalls on dev; ties go to the mix that finds more planted defects.

    The first version of the second rule was "as many places as possible within one point of the best". It chose all 20 although the
    share of right warnings fell from 14.5% to 11.1%: one point is too wide when all mixes lie between 6.0% and 6.6%. It was replaced
    after seeing dev results, before any result of 2022-2025 was seen."""
    growth, rows = growth_scores(lab.series, lab.vehicle), []
    alone = {n: mixer(n, 20) for n in growth}
    for n, mix in alone.items():
        rows.append({"mix": n, **lab.grade(lab.alerts(mix(lab.base.s_main, growth)), "dev")})
    one = pd.DataFrame(rows).set_index("mix").join(planted(lab, alone, "dev"))
    one.to_csv(folder / "detectors_dev.csv")
    log.info("DETECTORS ALONE, DEV\n%s", one.round(3).to_string())
    best = one.sort_values(["new_caught", "planted_found"], ascending=False).index[0]

    mixes = {f"{k} places": mixer(best, k) for k in PLACES}
    mixes |= {f"{k} places, FDR": mixer(best, k, True) for k in PLACES if k}
    rows = [{"mix": n, **lab.grade(lab.alerts(mix(lab.base.s_main, growth)), "dev")} for n, mix in mixes.items()]
    two = pd.DataFrame(rows).set_index("mix").join(planted(lab, mixes, "dev", names={best}))
    two.to_csv(folder / "places_dev.csv")
    log.info("PLACES FOR %s, DEV\n%s", best, two.round(3).to_string())
    plain = two[~two.index.str.contains("FDR")]
    places = int(plain.sort_values(["new_caught", "planted_found"], ascending=False).index[0].split()[0])
    choice = {"detector": best, "places": places}
    (folder / "choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    log.info("CHOICE: %s", choice)
    return choice


def final(lab: Lab, folder) -> None:
    choice = json.loads((folder / "choice.json").read_text(encoding="utf-8"))
    growth, off, cfg = growth_scores(lab.series, lab.vehicle, {choice["detector"], "Poisson (as before)"}), lab.official, lab.cfg
    learned, start = lab.base.s_main, (cfg["detection"]["baseline_months"], cfg["detection"]["expected_floor"])
    new, rnd = mixer(choice["detector"], choice["places"]), np.random.default_rng(cfg["seed"])
    simple = poisson_score(off.counts, *start)
    chance = rnd.random(lab.series.counts.shape)
    methods = {"Version 1": ("issues", lambda b: lab.alerts([(learned, None, b)], budget=b, skip_known=False)),
               "Version 1, known problems skipped": ("issues", lambda b: lab.alerts([(learned, None, b)], budget=b)),
               "Version 2 (current)": ("issues", lambda b: lab.alerts(new(learned, growth, b) if b == 20 else [
                   (growth[choice["detector"]], None, round(b * choice["places"] / 20)), (learned, None, 0)], budget=b)),
               "Official component, same ranking": ("official", lambda b: lab.alerts([(lab.base.s_off, None, b)], "official", b)),
               "Poisson test": ("official", lambda b: lab.alerts([(simple, None, b)], "official", b)),
               "Random": ("issues", lambda b: lab.alerts([(chance, None, b)], budget=b))}
    rows, caught, test = [], {}, lab.recalls("test")
    for name, (kind, f) in methods.items():
        a = f(20)
        caught[name] = lab.caught(a, kind, test)
        low, high = bootstrap_ci(caught[name])
        rows += [{"method": name, "period": p, **lab.grade(a, p, kind)} for p in ("dev", "test")]
        new_only = a[earlier_step(a, lab.base.pairs[kind][1]).isna()]
        judged = new_only[new_only["alert_date"].between(cfg["split"]["test_start"], cfg["split"]["test_end"])]
        r_low, r_high = bootstrap_ci(alert_outcomes(judged, lab.base.pairs[kind][1], cfg["evaluation"]["false_alarm_window_months"]))
        rows[-1] |= {"new_caught_low": low, "new_caught_high": high, "new_right_low": r_low, "new_right_high": r_high}
    runs = [lab.grade(lab.alerts([(np.random.default_rng(s).random(learned.shape), None, 20)]), "test") for s in range(20)]
    rows[-1] |= pd.DataFrame(runs).mean().to_dict()
    res = pd.DataFrame(rows)
    res.to_csv(folder / "results.csv", index=False)
    log.info("RESULTS\n%s", res.round(3).to_string(index=False))

    found = planted(lab, {"Version 1": mixer(None, 0), "Version 1, known problems skipped": mixer(None, 0), "Version 2 (current)": new}, "test", runs=6, names={choice["detector"]})
    found.to_csv(folder / "planted_test.csv")
    log.info("PLANTED DEFECTS 2022-2024\n%s", found.round(3).to_string())

    main, rows = "Version 2 (current)", []
    for n, theirs in caught.items():
        if n != main:
            a, b, p = mcnemar(caught[main], theirs)
            d = caught[main].astype(int) - theirs.astype(int)
            low, high = bootstrap_ci(d, n=2000)
            rows.append({"compared_with": n, "extra": d.mean(), "low": low, "high": high, "only_new_method": a, "only_other": b, "p": p})
    sig = pd.DataFrame(rows)
    sig["p_corrected"] = holm(sig["p"])
    sig.to_csv(folder / "significance.csv", index=False)
    log.info("SIGNIFICANCE (new warnings only)\n%s", sig.round(3).to_string(index=False))

    # False alarms at equal coverage: every method may raise as many warnings as it needs.
    rows = []
    for name, (kind, f) in methods.items():
        for b in (5, 10, 15, 20, 30, 40, 60):
            g = lab.grade(f(b), "test", kind)
            rows.append({"method": name, "per_month": b, "caught": g["new_caught"], "false_alarms": 1 - g["right"], "false_alarms_new": 1 - g["new_right"], "new_warnings": g["new_warnings"]})
    curve = pd.DataFrame(rows)
    curve.to_csv(folder / "budget_curve.csv", index=False)
    target = curve[(curve["method"] == "Version 1") & (curve["per_month"] == 20)]["caught"].iloc[0]
    equal = [{"method": n, "recalls_caught": target, "warnings_per_month": np.interp(target, g["caught"], g["per_month"]),
              "share_wrong": np.interp(target, g["caught"], g["false_alarms"]), "share_wrong_new": np.interp(target, g["caught"], g["false_alarms_new"]),
              "false_alarms_per_month": np.interp(target, g["caught"], g["false_alarms"] * g["per_month"])} for n, g in curve.sort_values("caught").groupby("method", sort=False)]
    pd.DataFrame(equal).to_csv(folder / "equal_coverage.csv", index=False)
    log.info("EQUAL COVERAGE\n%s\n%s", curve.round(3).to_string(index=False), pd.DataFrame(equal).round(3).to_string(index=False))


def publicity(lab: Lab, folder) -> None:
    """Complaints about the recalled vehicle and component around the announcement, without recall letters."""
    s, pairs = lab.official, lab.base.pairs["official"][0]
    start = s.months.get_indexer(pairs["event_date"].dt.to_period("M"))
    ok = (start >= 12) & (start + 12 < len(s.months))
    r, t = pairs["series_id"].to_numpy()[ok], start[ok]
    window = np.stack([s.counts[r, t + k] for k in range(-12, 13)], axis=1)
    use = window[:, :12].sum(axis=1) > 0
    first = pd.Series(range(use.sum())).groupby(pairs["event_id"].to_numpy()[ok][use]).first()        # one vehicle group per recall, so big recalls do not dominate
    rows = []
    rng = np.random.default_rng(lab.cfg["seed"])
    w = window[use]
    ids = pd.factorize(pairs["event_id"].to_numpy()[ok][use])[0]
    per = np.zeros((ids.max() + 1, 25))
    np.add.at(per, ids, w)
    boot = [per[rng.integers(0, len(per), len(per))].sum(axis=0) for _ in range(1000)]
    normal = per[:, :9].sum() / 9
    rel = np.array([b / (b[:9].sum() / 9) for b in boot])
    for k in range(25):
        rows.append({"month": k - 12, "relative": per[:, k].sum() / normal, "low": np.percentile(rel[:, k], 2.5), "high": np.percentile(rel[:, k], 97.5), "recalls": len(first)})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "publicity.csv", index=False)
    log.info("PUBLICITY: complaints relative to months -12 to -4 before the recall\n%s", out.round(2).to_string(index=False))


def forecast(lab: Lab, folder) -> None:
    """One question per month: how many complaints in the next three? Lower is better (mean Poisson deviance)."""
    rows = []
    for level, s in (("Vehicle and component", lab.official), ("Issue", lab.series)):
        recent, before = recent_and_before(s.counts)
        year = np.array([m.year for m in s.months])
        last = np.full(recent.shape, np.nan)
        last[:, 12:] = recent[:, :-12]
        smooth = np.full(recent.shape, np.nan)
        lv = recent[:, 2].astype(float)
        for t in range(5, recent.shape[1]):
            lv = 0.7 * lv + 0.3 * recent[:, t - 3]
            smooth[:, t] = lv
        ex, se = exposure_ratio(s, lab.vehicle), seasonal_factor(s)
        guesses = {"Average of 12 months": before / 4, "Same months last year": last, "Exponential smoothing": smooth, "Average x season": before / 4 * se,
                   "Smoothing x season": smooth * se, "Average x exposure": before / 4 * ex, "Average x season x exposure": before / 4 * se * ex}
        for period, years in (("dev", range(2017, 2022)), ("test", range(2022, 2026))):
            use = np.isin(year, list(years)) & (before >= 6)
            x = recent[use]
            for name, g in guesses.items():
                mu = np.maximum(g[use], 0.5)
                dev = 2 * (np.where(x > 0, x * np.log(np.maximum(x, 1) / mu), 0) - (x - mu))
                rows.append({"series": level, "period": period, "forecast": name, "deviance": dev.mean(), "mean_error": np.abs(x - mu).mean(), "months": int(use.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "forecast.csv", index=False)
    log.info("FORECASTS\n%s", out.round(3).to_string(index=False))


def cold(lab: Lab, folder) -> None:
    """New models: recalls in the first two years after the first complaint about a car."""
    choice = json.loads((folder / "choice.json").read_text(encoding="utf-8"))
    v, months = lab.vehicle, lab.series.months
    first = np.where(v.counts.any(axis=1), (v.counts > 0).argmax(axis=1), len(months))[vehicle_rows(lab.series, v)]
    age = np.arange(len(months))[None, :] - first[:, None]
    young = (age < 24) & (first > 12)[:, None]                      # cars that were already there in 2013 have an unknown age
    growth = growth_scores(lab.series, v, {choice["detector"], "Pooled with similar cars"})
    recent, rows = rolling_sum(lab.series.counts, 3), []
    normal = lab.enough["issues"].copy()
    for name, minimum, detector in (("As now (3 complaints)", 3, choice["detector"]), ("2 complaints are enough for new models", 2, choice["detector"]),
                                    ("2 complaints, pooled with similar cars", 2, "Pooled with similar cars")):
        lab.enough["issues"] = normal | lab.after(young & (recent >= minimum))
        a = lab.alerts(mixer(detector, choice["places"])(np.nan_to_num(lab.base.s_main, nan=0.0), growth))
        s, t = a["series_id"].to_numpy(), months.get_indexer(pd.PeriodIndex(a["alert_month"], freq="M"))
        a["young"] = young[s, t]
        pairs = lab.base.pairs["issues"][0]
        at = months.get_indexer(pairs["event_date"].dt.to_period("M"))
        new_car = pairs["event_id"][(at >= 0) & young[pairs["series_id"], np.maximum(at, 0)]].unique()
        for period in ("dev", "test"):
            r = lab.recalls(period)
            c = lab.caught(a, "issues", r[r["campaign_no"].isin(new_car)])
            g = lab.grade(a, period)
            rows.append({"rule": name, "period": period, "recalls_of_new_models": len(c), "caught": c.mean(), "all_recalls_caught": g["new_caught"], "right": g["right"],
                         "warnings_on_new_models": int(a[a["alert_date"].dt.year.isin(range(2017, 2022) if period == "dev" else range(2022, 2026))]["young"].sum())})
    lab.enough["issues"] = normal
    out = pd.DataFrame(rows)
    out.to_csv(folder / "cold_start.csv", index=False)
    log.info("NEW MODELS\n%s", out.round(3).to_string(index=False))


STEPS = {"publicity": publicity, "forecast": forecast, "choose": choose, "final": final, "cold": cold}


def main() -> None:
    cfg, begin = load_config(), time.time()
    folder = resolve(cfg["paths"]["processed"]) / "smarter"
    folder.mkdir(exist_ok=True)
    lab = Lab(load_tables(cfg), cfg)
    for name in sys.argv[1:] or STEPS:
        STEPS[name](lab, folder)
    log.info("Finished in %.0f s", time.time() - begin)


if __name__ == "__main__":
    main()
