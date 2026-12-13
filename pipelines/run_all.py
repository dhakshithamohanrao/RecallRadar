"""Rebuild everything from the raw files as one Prefect flow: tables, text models, issues, alerts, evaluation, artifacts.

Run from the project root:  python pipelines/run_all.py
Each stage is still its own script and can be run alone; the flow runs them in order, times them and stops at the first
failure. The last stage writes data/state, which the monthly refresh (run_refresh.py) starts from.
"""
from recallradar.utils.flow import prefect_home, run_script

prefect_home()
from prefect import flow, task

from recallradar.utils.logger import get_logger

STAGES = [["run_ingestion.py"], ["run_text.py"], ["run_clustering.py"], ["run_clustering.py", "--tfidf"], ["run_detection.py"],
          ["run_evaluation.py"], ["run_trust.py"], ["run_label_check.py"], ["run_smarter.py"], ["run_refit.py"], ["run_ai.py"], ["run_ranking.py"],
          ["run_export.py"], ["run_refresh.py", "--make-state"]]

log = get_logger("run_all")


@flow(name="full-rebuild")
def rebuild() -> dict[str, float]:
    minutes = {}
    for i, (script, *args) in enumerate(STAGES, 1):
        name = " ".join([script, *args])
        log.info("=== %d/%d  %s ===", i, len(STAGES), name)
        minutes[name] = task(name=name)(run_script)(script, *args)
    log.info("Full rebuild finished in %.0f minutes", sum(minutes.values()))
    return minutes


if __name__ == "__main__":
    rebuild()
