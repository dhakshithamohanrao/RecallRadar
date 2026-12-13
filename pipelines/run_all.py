"""Rebuild everything from the raw files: tables, text models, issues, alerts, evaluation, artifacts.

Run from the project root:  python pipelines/run_all.py
"""
import subprocess
import sys
from pathlib import Path

from recallradar.utils.logger import get_logger

STAGES = [["run_ingestion.py"], ["run_text.py"], ["run_clustering.py"], ["run_clustering.py", "--tfidf"], ["run_detection.py"],
          ["run_evaluation.py"], ["run_trust.py"], ["run_label_check.py"], ["run_smarter.py"], ["run_refit.py"], ["run_ai.py"], ["run_ranking.py"],
          ["run_export.py"]]


log = get_logger("run_all")


def main() -> None:
    here = Path(__file__).parent
    for i, stage in enumerate(STAGES, 1):
        log.info("=== %d/%d  %s ===", i, len(STAGES), " ".join(stage))
        subprocess.run([sys.executable, str(here / stage[0]), *stage[1:]], check=True)


if __name__ == "__main__":
    main()
