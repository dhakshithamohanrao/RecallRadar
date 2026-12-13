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


RISK_MODEL = "recallradar-risk"


def register_model(cfg: dict, model, params: dict, metrics: dict, tags: dict, name: str = RISK_MODEL) -> str | None:
    """Store the risk model of the newest year in the MLflow model registry and point the alias "current" at it.

    Returns the new version, or None where MLflow is not installed (the monthly refresh on GitHub, which keeps the
    model in its run instead). See the versions with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
    """
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment("detection")
    with mlflow.start_run(run_name="risk model"):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags(tags)
        from importlib.metadata import version as installed
        needs = [f"{p}=={installed(p)}" for p in ("lightgbm", "scikit-learn", "numpy", "pandas")]
        info = mlflow.lightgbm.log_model(model, name="model", registered_model_name=name, pip_requirements=needs)
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(name, "current", version)
    return version
