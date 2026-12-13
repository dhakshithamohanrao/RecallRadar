"""A short brief for one warning, made only from its own complaints.

No text is generated: the facts are counts, the sentences are quotes with their NHTSA number. `check` proves it for
every brief: each quote must stand in the complaint it names, each number must come out again when counted anew.
"""
import re

import numpy as np
import pandas as pd

from recallradar.ai.extraction import NONE, SYMPTOMS
from recallradar.evaluation.export import publishable

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])")
_SYMPTOM = re.compile("|".join(p for p, _ in SYMPTOMS.values()), re.IGNORECASE)
_DULL = re.compile(r"\b(?:dealer|manufacturer|recall|warranty|repaired|NHTSA|VIN|mileage|purchased|contacted)\b", re.IGNORECASE)
LONGEST = 240


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(publishable(text)) if 30 <= len(s.strip()) <= LONGEST]


def typical(vectors: np.ndarray, n: int = 3, variety: float = 0.3) -> list[int]:
    """The complaints closest to the middle of the group that do not repeat each other."""
    v = vectors.astype(np.float32)
    middle = v.mean(axis=0)
    near, chosen = v @ (middle / max(np.linalg.norm(middle), 1e-9)), []
    while len(chosen) < min(n, len(v)):
        repeat = (v @ v[chosen].T).max(axis=1) if chosen else np.zeros(len(v))
        score = (1 - variety) * near - variety * repeat
        score[chosen] = -np.inf
        chosen.append(int(score.argmax()))
    return chosen


_NOTHING = re.compile(r"https?:|\bno (?:prior |other )?(?:warning|symptom|indication)|\bmy vehicle has never\b|\b(?:online|internet|google|forum|article)\b", re.IGNORECASE)


def _worth(sentence: str, place: int) -> float:
    """How much a sentence says about the failure; below zero means nothing."""
    words = {m.group(0).lower() for m in _SYMPTOM.finditer(sentence)}
    if not words or _NOTHING.search(sentence):
        return -10.0
    return len(words) - 0.6 * len(_DULL.findall(sentence)) - 0.1 * min(place, 5)


def best_sentence(text: str) -> str:
    """The sentence that says what went wrong, or nothing when no sentence does."""
    found = sentences(text)
    worth = [_worth(s, k) for k, s in enumerate(found)]
    return found[int(np.argmax(worth))] if found and max(worth) > -1 else ""


def facts(f: pd.DataFrame) -> dict:
    """Counts over the complaints of one warning."""
    out = {"complaints": len(f)}
    for col in ("part", "symptom"):
        named = f.loc[f[col].ne(NONE), col]
        out[col] = named.mode().iat[0] if len(named) else NONE
        out[f"{col}_n"] = int(named.eq(out[col]).sum())
    speed = f["speed_mph"].dropna()
    where = f["conditions"].str.split("|").explode().fillna("")
    where = where[where.ne("")].value_counts()
    out |= {"speed_n": len(speed), "speed_median": float(speed.median()) if len(speed) else np.nan,
            "condition": where.index[0] if len(where) else NONE, "condition_n": int(where.iloc[0]) if len(where) else 0}
    return out | {q.replace(" ", "_"): int(f["consequence"].eq(q).sum()) for q in ("injury", "crash", "fire", "near crash", "stranded")}


def brief(f: pd.DataFrame, vectors: np.ndarray) -> tuple[dict, list[dict]]:
    """(facts, quotes) for the complaints of one warning; `f` holds odi_no, text and the extracted facts."""
    quotes = []
    for i in typical(vectors, n=10):
        s = best_sentence(f["text"].iat[i])
        if s and s.lower() not in {q["quote"].lower() for q in quotes}:
            quotes.append({"odi_no": f["odi_no"].iat[i], "quote": s})
        if len(quotes) == 3:
            break
    return facts(f), quotes


def check(made: dict, quotes: list[dict], f: pd.DataFrame) -> list[str]:
    """Everything in the brief that its complaints do not support. Empty when the brief is right."""
    source, again = {o: publishable(t) for o, t in zip(f["odi_no"], f["text"])}, facts(f)
    wrong = [f"quote of {q['odi_no']} is not in that complaint" for q in quotes if q["quote"] not in source.get(q["odi_no"], "")]
    return wrong + [f"{k} is {made.get(k)}, counted {v}" for k, v in again.items() if made.get(k) != v and not (pd.isna(v) and pd.isna(made.get(k)))]
