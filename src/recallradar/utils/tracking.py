"""MLflow logging with a local SQLite file."""
import os

import pandas as pd

from recallradar.utils.paths import resolve


def log_run(cfg: dict, experiment: str, name: str, params: dict, metrics: dict) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if pd.notna(v)})
        mlflow.log_artifact(str(resolve("config/config.yaml")))
