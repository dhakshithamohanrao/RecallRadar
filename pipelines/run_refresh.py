"""The monthly refresh as a Prefect flow: download, check, add the new complaints, rebuild the warnings and the dashboard files.

    python pipelines/run_refresh.py --download     what GitHub runs every month (.github/workflows/refresh.yml)
    python pipelines/run_refresh.py                the same with the files already in data/raw
    python pipelines/run_refresh.py --make-state   once, after a full rebuild (run_all.py), to start data/state

A drift check that fails stops the flow before anything is written to data/artifacts or data/state, so the dashboard
keeps the last good data and GitHub reports the failed run. The issues stay as they were found; only new complaints are
read by the sentence model.
"""
import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime

from recallradar.refresh import (
    assign_new,
    dates,
    drift_step,
    folders,
    keep_published,
    load_tables,
    make_state,
    overrides,
    save_state,
    start_processed,
)
from recallradar.utils.flow import prefect_home, run_script

prefect_home()
from prefect import flow, task

from recallradar.evaluation.export import save
from recallradar.ingestion.download import download_all, download_date
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger, run_id
from recallradar.utils.paths import resolve

log = get_logger("run_refresh")


class DriftError(RuntimeError):
    """The new files differ too much from the last ones to trust the warnings."""


@task(retries=1, retry_delay_seconds=60)
def download(cfg: dict) -> str:
    return download_all(folders(cfg)[0])


@task
def ingest(downloaded: str) -> float:
    return run_script("run_ingestion.py", overrides=f"scope.received_to={downloaded}")


@task
def check_drift(cfg: dict) -> tuple[dict, dict]:
    tables = load_tables(folders(cfg)[1])
    found = dates(tables["complaints"])
    report = drift_step(cfg, tables, found["series.last_month"])
    save({"drift": report.astype({"value": str})}, cfg)        # shown on the About page, also after a failed check
    failed = report[report["status"] == "fail"]
    if len(failed):
        raise DriftError("Drift checks failed: " + "; ".join(f"{r.check} ({r.detail})" for r in failed.itertuples()))
    return found, {s: int(n) for s, n in report["status"].value_counts().items()}


@task
def new_complaints(cfg: dict) -> dict:
    from recallradar.nlp.embeddings import encode, load_model
    start_processed(cfg)
    model = load_model(cfg)
    return assign_new(cfg, load_tables(folders(cfg)[1])["complaints"], lambda texts: encode(texts, cfg, model).astype("float32"))


@flow(name="monthly-refresh", log_prints=True)
def refresh(get_files: bool) -> dict:
    cfg, began = load_config(), time.time()
    downloaded = download(cfg) if get_files else download_date(folders(cfg)[0])
    minutes = {"ingestion": ingest(downloaded)}
    found, drift = check_drift(cfg)
    log.info("Data up to %s, last complete month %s", found["scope.received_to"], found["series.last_month"])
    added = new_complaints(cfg)
    same = overrides(found)
    minutes["detection"] = task(name="detection")(run_script)("run_detection.py", overrides=same)
    kept = task(name="keep published warnings")(keep_published)(cfg)
    for name, script, args in (("recall table", "run_evaluation.py", ("--live",)),
                               ("topics and briefs", "run_ai.py", ("topics", "new_briefs")),
                               ("chances", "run_ranking.py", ("ranges", "why", "sisters")), ("dashboard files", "run_export.py", ("--live",))):
        minutes[name] = task(name=name)(run_script)(script, *args, overrides=same)
    tables = load_tables(folders(cfg)[1])
    save_state(cfg, tables, downloaded)
    meta = json.loads((resolve(cfg["paths"]["artifacts"]) / "meta.json").read_text(encoding="utf-8"))
    report = {"run": run_id(), "finished": datetime.now(UTC).isoformat(timespec="seconds"), "data_downloaded": downloaded,
              "last_complaint": found["scope.received_to"], "last_month": found["series.last_month"], "drift": drift,
              "new_complaints": added, "warnings": kept, "alerts": meta["alerts"], "minutes": {k: round(v, 1) for k, v in minutes.items()},
              "total_minutes": round((time.time() - began) / 60, 1), "where": "GitHub Actions" if os.environ.get("GITHUB_ACTIONS") else "this computer"}
    (resolve(cfg["paths"]["artifacts"]) / "refresh.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Refresh finished: %s", report, extra={"refresh": report})
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download the NHTSA files first")
    ap.add_argument("--make-state", action="store_true", help="start data/state from a full rebuild")
    a = ap.parse_args()
    if a.make_state:
        cfg = load_config()
        make_state(cfg, load_tables(folders(cfg)[1]), download_date(folders(cfg)[0]))
        log.info("State written to %s", folders(cfg)[3])
        return
    try:
        refresh(a.download)
    except DriftError as err:
        log.error("%s", err)
        sys.exit(2)


if __name__ == "__main__":
    main()
