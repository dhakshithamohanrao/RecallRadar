"""Flag copied complaints: exact copies within a week count once; `near_copies` finds slightly changed ones."""
import re

import numpy as np
import pandas as pd

from recallradar.nlp.issue_text import issue_text
from recallradar.preprocessing.clean_text import text_key


def flag_duplicates(df: pd.DataFrame, days: int = 7, min_key: int = 40) -> pd.Series:
    """True for every later copy. The first complaint of each group stays False.

    Only looks back in time, so a flag never depends on a future complaint.
    """
    order = df.sort_values(["received_date", "odi_no"], kind="stable")
    key = order["text"].map(text_key)
    gap = order.groupby([order["make"], key])["received_date"].diff()
    dup = (gap <= pd.Timedelta(days=days)) & (key.str.len() >= min_key)
    return dup.reindex(df.index)


def shingles(text: str, n: int = 5) -> set[str]:
    key = text_key(text)
    return {key[i:i + n] for i in range(len(key) - n + 1)}


def overlap(a: str, b: str) -> float:
    """Shared five-letter pieces, as a share of all pieces of both texts (0 = nothing in common, 1 = equal)."""
    x, y = shingles(a), shingles(b)
    return len(x & y) / len(x | y) if x and y else 0.0


_MILEAGE = re.compile(r"MILEAGE WAS (?:APPROXIMATELY |ABOUT )?(\d[\d,]*)", re.IGNORECASE)
_HOTLINE = re.compile(r"\bTHE CONTACT\b", re.IGNORECASE)


def _different_car(a: str, b: str) -> bool:
    x, y = _MILEAGE.search(a), _MILEAGE.search(b)
    return bool(x and y) and x.group(1).strip(",") != y.group(1).strip(",")


def near_copies(df: pd.DataFrame, vectors: np.ndarray, days: int = 90, min_key: int = 80, min_similarity: float = 0.90,
                min_overlap: float = 0.60, hotline_overlap: float = 0.80) -> pd.DataFrame:
    """Copies with small changes: same make and model, nearly the same meaning AND mostly the same letters.

    One row per later copy with the earlier complaint it repeats. Both tests must agree: meaning alone would join two
    owners with the same failure, which are exactly the complaints that must stay apart. Looks back in time only.

    Hotline staff type every call into the same sentences, so there the letters are compared without those sentences and
    more strictly, and two different mileages mean two cars.
    """
    d = df.assign(pos=np.arange(len(df)), day=df["received_date"].to_numpy("datetime64[D]").astype(int))
    d = d[d["text"].str.len() >= min_key].sort_values(["day", "odi_no"], kind="stable")
    rows = []
    for _, g in d.groupby(["make", "model"], sort=False):
        pos, day, text = g["pos"].to_numpy(), g["day"].to_numpy(), g["text"].to_numpy()
        v = vectors[pos].astype(np.float32)
        for start in range(0, len(g), 2000):                       # blocks keep the similarity table small
            end = min(start + 2000, len(g))
            first = np.searchsorted(day, day[start] - days)
            sim = v[start:end] @ v[first:end].T
            later = np.arange(start, end)[:, None]
            earlier = np.arange(first, end)[None, :]
            ok = (sim >= min_similarity) & (earlier < later) & (day[later] - day[earlier] <= days)
            for i, j in zip(*np.nonzero(ok)):
                a, b = text[start + i], text[first + j]
                hotline = bool(_HOTLINE.search(a) and _HOTLINE.search(b))
                if hotline and _different_car(a, b):
                    continue
                share = overlap(issue_text(a), issue_text(b)) if hotline else overlap(a, b)
                if share >= (hotline_overlap if hotline else min_overlap):
                    rows.append((pos[start + i], pos[first + j], float(sim[i, j]), share))
    out = pd.DataFrame(rows, columns=["copy", "of", "similarity", "overlap"])
    return out.sort_values("overlap", ascending=False).drop_duplicates("copy").sort_values("copy").reset_index(drop=True)
