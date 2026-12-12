"""Read config/config.yaml once."""
from functools import cache

import yaml

from recallradar.utils.paths import resolve


@cache
def load_config(path: str = "config/config.yaml") -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
