"""Read config/config.yaml once."""
from functools import lru_cache

import yaml

from recallradar.utils.paths import resolve


@lru_cache(maxsize=None)
def load_config(path: str = "config/config.yaml") -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
