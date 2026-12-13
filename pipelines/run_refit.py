"""Regroup the complaints every quarter and compare with the groups that were fitted once (2014-2021).

Run from the project root:  python pipelines/run_refit.py fit      (about a minute per quarter, results are kept)
                            python pipelines/run_refit.py compare  (after run_smarter.py choose)
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib.externals.loky.process_executor import TerminatedWorkerError
from run_detection import score_monitor
from run_smarter import Lab, growth_scores, mixer

from recallradar.alerts.alert_rules import known_problem
from recallradar.clustering.assign_new import UNASSIGNED
from recallradar.clustering.label_clusters import keywords
from recallradar.clustering.refit import assign_growing, grow_catalogue, quarter_clusters
from recallradar.evaluation.citations import recall_talk_share
from recallradar.evaluation.data import event_pairs, load_tables
from recallradar.evaluation.metrics import bootstrap_ci, mcnemar
from recallradar.nlp.embeddings import embed_complaints
from recallradar.nlp.issue_text import issue_texts
from recallradar.timeseries.build_series import usable
from recallradar.timeseries.detectors import rolling_sum
from recallradar.timeseries.issue_series import monitor_issues
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_refit")
COLUMNS = ["odi_no", "received_date", "component_group", "is_recall_notice", "is_duplicate", "is_short", "is_english"]


def quarters(cfg: dict) -> list[pd.Timestamp]:
    last = pd.Period(cfg["series"]["last_month"], "M").to_timestamp()
    return list(pd.date_range(cfg["refit"]["first"], last, freq="QS"))


def fit(complaints: pd.DataFrame, vectors: np.ndarray, cfg: dict, folder) -> None:
    for when in quarters(cfg):
        file = folder / f"clusters_{when:%Y_%m}.pkl"
        if file.exists():
            continue
        start = time.time()
        try:
            clusters, centres, members = quarter_clusters(complaints, vectors, when, cfg, jobs=3)
        except (MemoryError, TerminatedWorkerError):
            log.info("%s: not enough memory for three helpers, once more with one", when.date())
            clusters, centres, members = quarter_clusters(complaints, vectors, when, cfg, jobs=1)
        with open(file, "wb") as f:
            pickle.dump((clusters, centres, members), f)
        log.info("%s: %d clusters from complaints before that day (%.0f s)", when.date(), len(clusters), time.time() - start)


def catalogue(complaints: pd.DataFrame, vectors: np.ndarray, cfg: dict, folder) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(issues that were born later and are worth watching, label of every usable complaint)."""
    processed, c = resolve(cfg["paths"]["processed"]), cfg["clustering"]
    start = pd.Timestamp(cfg["refit"]["first"])
    issues = pd.read_parquet(processed / "issues.parquet")[["issue_id", "component_group", "seed_size"]].assign(born=start)
    centroids, text, words, talk = np.load(processed / "issue_centroids.npy"), complaints["text"], {}, {}
    for when in quarters(cfg):
        with open(folder / f"clusters_{when:%Y_%m}.pkl", "rb") as f:
            clusters, centres, members = pickle.load(f)  # nosec B301 - a file this project wrote itself
        known = len(issues)
        issues, centroids, where = grow_catalogue(issues, centroids, clusters, centres, when, c["merge_min_similarity"])
        ids = pd.Series(issues["issue_id"].to_numpy()[where[members["cluster"]]], index=members["row"])
        ids = ids[ids.isin(issues["issue_id"].iloc[known:])]
        if len(ids):
            named = pd.concat([keywords(text.loc[g.index], g) for _, g in ids.groupby(ids.map(issues.set_index("issue_id")["component_group"]))])
            words |= named.to_dict()
            rows = complaints.loc[ids.index]
            talk |= recall_talk_share(rows, pd.DataFrame({"odi_no": rows["odi_no"], "issue_id": ids.to_numpy()})).to_dict()
        log.info("%s: %d of %d clusters are new failures", when.date(), len(issues) - known, len(clusters))
    use = usable(complaints)
    label = assign_growing(use, vectors[complaints.index.get_indexer(use.index)], issues, centroids, quarters(cfg), c["assign_min_similarity"])
    later = issues[issues["issue_id"].isin(words)]
    later = later.assign(keywords=later["issue_id"].map(words), recall_talk=later["issue_id"].map(talk).fillna(0))
    later["watched"] = later["recall_talk"] <= c["max_recall_talk"]
    log.info("%d issues were added after 2021, %d of them only talk about recalls", len(later), (~later["watched"]).sum())
    return later, label


class Refitted(Lab):
    """The same laboratory on the growing catalogue."""

    def __init__(self, lab: Lab, later: pd.DataFrame, label: pd.DataFrame):
        old = lab.base.monitor
        was = old.assigned.set_index("odi_no")["issue_id"]
        raw = pd.read_parquet(resolve(lab.cfg["paths"]["processed"]) / "complaint_issue.parquet").set_index("odi_no")["issue_id"]
        family = pd.DataFrame({"raw": raw, "family": was}).drop_duplicates("raw").set_index("raw")["family"].to_dict()      # original issue -> joined issue
        family |= dict.fromkeys(later.loc[~later["watched"], "issue_id"], "recall_talk")
        assigned = label.assign(issue_id=label["issue_id"].map(lambda i: family.get(i, i)))
        watched = pd.concat([old.issues, later[later["watched"]]], ignore_index=True)
        monitor = monitor_issues(old.complaints.drop(columns="issue_id"), watched, assigned, lab.cfg)
        self.cfg, self.tables, self.base = lab.cfg, lab.tables, type("Base", (), {})()
        self.series, self.vehicle, self.official, self.first = monitor.series, monitor.vehicle, lab.official, lab.first
        months = monitor.series.months
        birth = later.set_index("issue_id")["born"].dt.to_period("M")
        # An alert is dated the day after its month: an issue born on 1 April may already warn with the March counts.
        born = np.array([months.get_loc(birth[i]) - 1 if i in birth.index else 0 for i in monitor.series.keys["issue_id"]])
        self.base.monitor = monitor
        self.base.pairs = {**lab.base.pairs, "issues": event_pairs(lab.tables, monitor.series.keys, lab.cfg)}
        self.base.s_main, self.base.b_main, self.base.models_main = score_monitor(monitor.series, monitor.vehicle, lab.tables, lab.cfg, born=born)
        self.known = {**lab.known, "issues": known_problem(self.series, self.base.pairs["issues"][1])}
        alive = np.arange(len(months))[None, :] >= born[:, None]
        self.enough = {**lab.enough, "issues": self.after(rolling_sum(self.series.counts, 3) >= 3) & alive}
        self.born = born


def compare(lab: Lab, later: pd.DataFrame, label: pd.DataFrame, folder, out) -> None:
    choice = json.loads((out / "choice.json").read_text(encoding="utf-8"))
    mix, test, rows, caught, new = mixer(choice["detector"], choice["places"]), lab.recalls("test"), [], {}, Refitted(lab, later, label)
    for name, x in (("Groups fitted once (2014-2021)", lab), ("Groups refitted every quarter", new)):
        a = x.alerts(mix(x.base.s_main, growth_scores(x.series, x.vehicle, {choice["detector"]})))
        caught[name] = x.caught(a, "issues", test)
        low, high = bootstrap_ci(caught[name])
        u = x.base.monitor.complaints
        free = u["issue_id"].eq(UNASSIGNED).groupby(u["received_date"].dt.year).mean()
        from_new = a["issue_id"].isin(later["issue_id"]) & a["alert_date"].dt.year.between(2022, 2025)
        rows.append({"method": name, **x.grade(a, "test"), "low": low, "high": high, "warnings_from_new_issues": int(from_new.sum()),
                     **{f"no_issue_{y}": free[y] for y in (2022, 2024, 2026)}})
    one, two = caught.values()
    a, b, p = mcnemar(two, one)
    low, high = bootstrap_ci(two.astype(int) - one.reindex(two.index).astype(int), n=2000)
    res = pd.DataFrame(rows).assign(gained=a, lost=b, p=p, lead=two.mean() - one.mean(), lead_low=low, lead_high=high)
    res.to_csv(out / "refit.csv", index=False)
    log.info("REFIT\n%s", res.T.to_string())
    later.to_parquet(folder / "later_issues.parquet", index=False)
    later[later["watched"]][["born", "component_group", "seed_size", "keywords"]].sort_values("seed_size", ascending=False).to_csv(out / "new_issues.csv", index=False)
    log.info("Largest new issues\n%s", later[later["watched"]].nlargest(12, "seed_size")[["born", "component_group", "seed_size", "keywords"]].to_string(index=False))


def main() -> None:
    cfg, begin = load_config(), time.time()
    processed = resolve(cfg["paths"]["processed"])
    folder, out = processed / "refit", processed / "smarter"
    folder.mkdir(exist_ok=True)
    steps = sys.argv[1:] or ["fit", "compare"]
    if "fit" in steps:                       # only the columns it needs: the helpers want the memory
        light = pd.read_parquet(resolve(cfg["paths"]["interim"]) / "complaints.parquet", columns=COLUMNS)
        ids = pd.read_parquet(processed / "issue_embeddings_ids.parquet", columns=["odi_no"])["odi_no"]
        assert ids.equals(light["odi_no"]), "run run_clustering.py first"
        fit(light, np.load(processed / "issue_embeddings.npy", mmap_mode="r"), cfg, folder)
    if "compare" in steps:
        tables = load_tables(cfg)
        vectors = embed_complaints(tables["complaints"], cfg, "issue_embeddings", issue_texts)
        later, label = catalogue(tables["complaints"], vectors, cfg, folder)
        compare(Lab(tables, cfg), later, label, folder, out)
    log.info("Finished in %.0f s", time.time() - begin)


if __name__ == "__main__":
    main()
