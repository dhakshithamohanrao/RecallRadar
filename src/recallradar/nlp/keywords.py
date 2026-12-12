"""Keyword rules: component groups found in the complaint text (config/components.yaml).

The simplest possible text model. Used as Baseline B and as the first classifier in Phase 5.
"""
import re

import pandas as pd

from recallradar.utils.config import load_config


def keyword_patterns() -> dict[str, re.Pattern]:
    spec = load_config("config/components.yaml")
    return {g["name"]: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in g["keywords"]) + r")\b", re.IGNORECASE)
            for g in spec["groups"]}


def keyword_hits(texts: pd.Series) -> pd.DataFrame:
    """Number of keyword matches per text and group."""
    return pd.DataFrame({name: texts.str.count(p) for name, p in keyword_patterns().items()},
                        index=texts.index)


def keyword_groups(texts: pd.Series, top: int = 2) -> pd.Series:
    """The `top` groups with the most matches, joined with |, or Other without a match."""
    hits = keyword_hits(texts)
    rank = hits.rank(axis=1, method="first", ascending=False)
    keep = (rank <= top) & (hits > 0)
    names = hits.columns.to_numpy()
    return pd.Series(["|".join(names[row]) or "Other" for row in keep.to_numpy()], index=texts.index)
