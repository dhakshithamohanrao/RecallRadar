"""Run pipeline scripts as Prefect tasks: each stage gets a name, a time, a log line and one retry where that makes sense.

Prefect runs without a server here: it keeps its small database in .cache/prefect, and the flow is an ordinary
Python program. The stages stay separate scripts so that any one of them can still be run by hand.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from recallradar.utils.config import OVERRIDES
from recallradar.utils.logger import get_logger, run_id
from recallradar.utils.paths import resolve

log = get_logger("flow")
PIPELINES = resolve("pipelines")


def prefect_home() -> None:
    os.environ.setdefault("PREFECT_HOME", str(resolve(".cache/prefect")))
    Path(os.environ["PREFECT_HOME"]).mkdir(parents=True, exist_ok=True)   # a fresh clone has no .cache yet
    os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    os.environ.setdefault("DO_NOT_TRACK", "1")              # no usage data is sent to Prefect
    os.environ.setdefault("PREFECT_LOGGING_LEVEL", "WARNING")


def run_script(script: str, *args: str, overrides: str = "") -> float:
    """One stage in its own Python process, with the run id and any config overrides. Returns its minutes."""
    env = {**os.environ, "RECALLRADAR_RUN_ID": run_id()}
    if overrides:
        env[OVERRIDES] = f"{os.environ.get(OVERRIDES, '')} {overrides}".strip()
    start = time.time()
    subprocess.run([sys.executable, str(Path(PIPELINES) / script), *args], check=True, env=env)
    minutes = (time.time() - start) / 60
    log.info("%s %s took %.1f min", script, " ".join(args), minutes, extra={"script": script, "minutes": round(minutes, 2)})
    return minutes
