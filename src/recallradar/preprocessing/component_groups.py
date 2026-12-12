"""Map the raw NHTSA component names to stable groups (config/components.yaml)."""
import re

import pandas as pd

from recallradar.utils.config import load_config


def component_group(raw: str, spec: dict | None = None) -> str:
    spec = spec or load_config("config/components.yaml")
    name = (raw or "").upper().strip()
    for g in spec["groups"]:
        if re.search(g["match"], name):
            return g["name"]
    return spec["other"]


def add_component_group(df: pd.DataFrame) -> pd.DataFrame:
    spec = load_config("config/components.yaml")
    mapping = {raw: component_group(raw, spec) for raw in df["component_raw"].unique()}
    return df.assign(component_group=df["component_raw"].map(mapping))


def primary_and_all(groups: list[str], other: str = "Other") -> tuple[str, str]:
    """A complaint lists its components in order: the first named one is primary."""
    known = [g for g in dict.fromkeys(groups) if g != other]
    return (known[0], "|".join(known)) if known else (other, other)
