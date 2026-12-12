"""Rebuild everything from the raw files: tables, text models, issues, alerts, evaluation, artifacts.

Run from the project root:  python pipelines/run_all.py
"""
import subprocess
import sys
from pathlib import Path

STAGES = [["run_ingestion.py"], ["run_text.py"], ["run_clustering.py"], ["run_clustering.py", "--tfidf"], ["run_detection.py"],
          ["run_evaluation.py"], ["run_export.py"]]


def main() -> None:
    here = Path(__file__).parent
    for i, stage in enumerate(STAGES, 1):
        print(f"\n=== {i}/{len(STAGES)}  {' '.join(stage)} ===", flush=True)
        subprocess.run([sys.executable, str(here / stage[0]), *stage[1:]], check=True)


if __name__ == "__main__":
    main()
