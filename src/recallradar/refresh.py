"""The monthly refresh: new complaints join the existing issues, then warnings, chances and dashboard files are rebuilt.

The issues themselves stay as they were found on 2014-2021, so a complaint that was already given an issue keeps it.
Only complaints that are new since the last refresh are read by the sentence model, which takes minutes without a GPU.
What the next refresh starts from is kept small in data/state and committed with the dashboard files:

    issues.parquet           the issue catalogue (fixed)
    issue_centroids.npy      one mean vector per issue (fixed)
    complaint_issue.parquet  the issue of every usable complaint so far (grows each month)
    profile.json             columns, types and row counts of the last published data, for the drift checks
"""
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recallradar.clustering.assign_new import assign
from recallradar.ingestion import drift
from recallradar.nlp.issue_text import issue_texts
from recallradar.timeseries.build_series import usable
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("refresh")
FIXED = ("issues.parquet", "issue_centroids.npy")
ASSIGNED = "complaint_issue.parquet"
PROFILE = "profile.json"


def folders(cfg: dict) -> tuple[Path, Path, Path, Path]:
    p = cfg["paths"]
    return resolve(p["raw"]), resolve(p["interim"]), resolve(p["processed"]), resolve(p["state"])


def dates(complaints: pd.DataFrame) -> dict[str, str]:
    """Config values that follow the data: the last complaint, and the last month that is complete."""
    last = complaints["received_date"].max()
    month = last.to_period("M") if last.is_month_end else last.to_period("M") - 1
    return {"scope.received_to": str(last.date()), "series.last_month": str(month)}


def overrides(values: dict[str, str]) -> str:
    return " ".join(f"{k}={v}" for k, v in values.items())


def load_tables(interim: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(interim / f"{name}.parquet") for name in ("complaints", "recalls", "investigations")}


def drift_step(cfg: dict, tables: dict[str, pd.DataFrame], last_month: str) -> pd.DataFrame:
    raw, _, _, state = folders(cfg)
    reference = json.loads((state / PROFILE).read_text(encoding="utf-8")) if (state / PROFILE).exists() else None
    report = drift.check(tables, last_month, raw, reference)
    for r in report.itertuples():
        (log.error if r.status == "fail" else log.warning if r.status == "warn" else log.info)(
            "drift %-34s %-4s %s", r.check, r.status, r.detail, extra={"check": r.check, "status": r.status})
    return report


def start_processed(cfg: dict) -> None:
    """Put the fixed issue files where the stages expect them."""
    _, _, processed, state = folders(cfg)
    processed.mkdir(parents=True, exist_ok=True)
    for name in FIXED:
        shutil.copy2(state / name, processed / name)


def assign_new(cfg: dict, complaints: pd.DataFrame, encode) -> dict:
    """Give every usable complaint that has no issue yet the nearest issue. `encode` turns texts into unit vectors."""
    _, _, processed, state = folders(cfg)
    saved = pd.read_parquet(state / ASSIGNED)
    issues, centroids = pd.read_parquet(state / FIXED[0]), np.load(state / FIXED[1])
    use = usable(complaints).reset_index(drop=True)
    todo = use[~use["odi_no"].isin(saved["odi_no"])].reset_index(drop=True)
    start = time.time()
    if len(todo):
        vectors = encode(issue_texts(todo))
        new = assign(todo, vectors, issues, centroids, cfg["clustering"]["assign_min_similarity"])[["odi_no", "issue_id"]]
    else:
        new = pd.DataFrame({"odi_no": pd.Series(dtype=str), "issue_id": pd.Series(dtype=str)})
    out = pd.concat([saved[saved["odi_no"].isin(use["odi_no"])], new], ignore_index=True)
    out.to_parquet(processed / ASSIGNED, index=False)
    found = {"complaints_read": len(todo), "joined_an_issue": int((new["issue_id"] != "unassigned").sum()), "seconds": round(time.time() - start),
             "no_longer_usable": int((~saved["odi_no"].isin(use["odi_no"])).sum())}
    log.info("New complaints: %s read, %s joined an issue, %s s", f"{found['complaints_read']:,}", f"{found['joined_an_issue']:,}",
             found["seconds"], extra=found)
    return found


def keep_published(cfg: dict) -> dict:
    """Warnings that were already published stay exactly as they were, with their numbers; only months after the last
    published one get new warnings. Retraining the ranking with one more month moves older scores a little (in a test,
    one new series changed 33 of 2,380 past warnings), and a warning that people have seen should not change afterwards.
    A new warning is left out when its vehicle and component had a published warning within the quiet period."""
    _, _, processed, _ = folders(cfg)
    new = pd.read_parquet(processed / "alerts.parquet")
    old = pd.read_parquet(resolve(cfg["paths"]["artifacts"]) / "alerts.parquet").drop(columns=["status", "earlier_step"], errors="ignore")
    with open(processed / "monitor.pkl", "rb") as f:
        series = pickle.load(f)["series"]  # nosec B301 - written by run_detection.py just before
    keys = ["issue_id", "make", "model", "year_group"]
    index = series.keys[keys].astype(str).reset_index().rename(columns={"index": "series_id"})
    old = old.astype({k: str for k in keys}).merge(index, on=keys, how="left").astype({"year_group": int})
    lost = int(old["series_id"].isna().sum())
    old = old.dropna(subset=["series_id"]).astype({"series_id": int})
    keywords = pd.read_parquet(processed / "monitored_issues.parquet").set_index("issue_id")["keywords"]
    old["keywords"] = old["issue_id"].map(keywords)
    last = old["alert_month"].max()
    later = new[new["alert_month"] > last].copy()
    month = lambda m: pd.PeriodIndex(m, freq="M").astype("int64")
    published = pd.Series(month(old["alert_month"]), index=series.group[old["series_id"]]).groupby(level=0).max()
    before = published.reindex(series.group[later["series_id"]]).to_numpy()
    quiet = ~np.isnan(before) & (month(later["alert_month"]) - before <= cfg["detection"]["cooldown_months"])
    later = later[~quiet].sort_values(["alert_date", "risk"], ascending=[True, False])
    first = int(old["alert_id"].str[1:].astype(int).max()) + 1
    later["alert_id"] = [f"A{i:05d}" for i in range(first, first + len(later))]
    out = pd.concat([old[new.columns], later], ignore_index=True)
    out.to_parquet(processed / "alerts.parquet", index=False)
    found = {"kept": len(old), "new": len(later), "left_out_quiet": int(quiet.sum()), "lost_series": lost, "last_published": str(last)}
    log.info("Published warnings kept: %s; new: %s (after %s), %s left out in a quiet period", found["kept"], found["new"], last,
             found["left_out_quiet"], extra=found)
    return found


def save_state(cfg: dict, tables: dict[str, pd.DataFrame], downloaded: str) -> None:
    """What the next refresh starts from. Written only after every step has passed."""
    _, _, processed, state = folders(cfg)
    state.mkdir(parents=True, exist_ok=True)
    pd.read_parquet(processed / ASSIGNED, columns=["odi_no", "issue_id"]).to_parquet(state / ASSIGNED, index=False, compression="zstd")
    drift.save_profile(drift.profile(tables, downloaded), state / PROFILE)


def make_state(cfg: dict, tables: dict[str, pd.DataFrame], downloaded: str) -> None:
    """The first state, from a full rebuild (python pipelines/run_refresh.py --make-state)."""
    _, _, processed, state = folders(cfg)
    state.mkdir(parents=True, exist_ok=True)
    for name in FIXED:
        shutil.copy2(processed / name, state / name)
    save_state(cfg, tables, downloaded)
