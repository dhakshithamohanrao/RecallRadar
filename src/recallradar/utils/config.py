"""Read config/config.yaml once, through Hydra, so that a run can change settings without editing the file.

Overrides use Hydra's syntax and come from the environment, because the stages are separate scripts:
    RECALLRADAR_OVERRIDES="scope.received_to=2027-01-31 series.last_month=2026-12" python pipelines/run_detection.py
The monthly refresh sets them from the newest file; nothing else needs to know.
"""
import os
from functools import cache

from recallradar.utils.paths import resolve

OVERRIDES = "RECALLRADAR_OVERRIDES"
MAIN = "config/config.yaml"


@cache
def load_config(path: str = MAIN) -> dict:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    file, overrides = resolve(path), os.environ.get(OVERRIDES, "").split() if path == MAIN else []
    with initialize_config_dir(str(file.parent.resolve()), version_base=None):
        cfg = compose(file.stem, overrides=overrides)
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return out
