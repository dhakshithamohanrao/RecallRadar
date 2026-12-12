"""The labelled test set: 200 random complaints (received 2022-2025) read without seeing NHTSA's component.

Every reader has an own file data/labelled/labels_<reader>.csv. A reader may stop early; all numbers
use the complaints that were labelled.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from recallradar.evaluation.metrics import bootstrap_ci

NOTHING = "No component named"


def read_labels(folder: Path) -> dict[str, pd.DataFrame]:
    """One table per reader, indexed by complaint number. The last answer of a reader counts."""
    out = {}
    for path in sorted(folder.glob("labels_*.csv")):
        d = pd.read_csv(path, dtype={"odi_no": str}).drop_duplicates("odi_no", keep="last")
        out[path.stem.removeprefix("labels_")] = d.set_index("odi_no")
    return out


def agreement(a: pd.Series, b: pd.Series) -> dict:
    """Share of equal labels, and Cohen's kappa, which removes the agreement expected by luck."""
    both = a.index.intersection(b.index)
    x, y = a.loc[both], b.loc[both]
    low, high = bootstrap_ci(x.eq(y))
    return {"complaints": len(both), "same": x.eq(y).mean(), "low": low, "high": high,
            "kappa": cohen_kappa_score(x, y) if len(both) else np.nan}


def grade(labels: pd.DataFrame, predictions: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """How often NHTSA's component and each model name the component the reader found in the text."""
    p = predictions.assign(odi_no=predictions["odi_no"].astype(str)).set_index("odi_no")
    known = labels[labels["component"] != NOTHING]
    p = p.loc[known.index]
    right = {"NHTSA main component": p["component_group"].eq(known["component"]),
             "NHTSA, any ticked component": pd.Series([c in g.split("|") for c, g in zip(known["component"], p["component_groups"])], p.index)}
    right |= {m: p[m].eq(known["component"]) for m in models}
    rows = []
    for name, r in right.items():
        low, high = bootstrap_ci(r)
        rows.append({"compared_with_reader": name, "complaints": len(r), "right": r.mean(), "low": low, "high": high})
    return pd.DataFrame(rows)
