"""Search by meaning without a language model on the server: one small list of numbers per word, made offline.

The word vectors imitate the sentence model used in the pipeline (see pipelines/run_ai.py, step "light").
This file needs only numpy and pandas, and the pipeline measures exactly this code.
"""
import itertools
import re

import numpy as np
import pandas as pd

_WORD = re.compile(r"[a-z][a-z]+")


def words_of(text: str) -> list[str]:
    """Single words and pairs of neighbours, so that "steering wheel" is more than its two words."""
    w = _WORD.findall(text.lower())
    return w + [f"{a} {b}" for a, b in itertools.pairwise(w)]


def unpack(table: pd.DataFrame) -> np.ndarray:
    """Vectors are stored as bytes per row, scaled to -127..127."""
    v = np.frombuffer(b"".join(table["vector"]), dtype=np.int8).reshape(len(table), -1).astype(np.float32)
    return v * table["scale"].to_numpy(np.float32)[:, None]


class SmallSearch:
    def __init__(self, words: pd.DataFrame, issues: pd.DataFrame):
        self.row = {w: i for i, w in enumerate(words["word"])}
        self.word_vectors = unpack(words) * words["weight"].to_numpy(np.float32)[:, None]
        v = unpack(issues)
        self.issue_vectors, self.ids = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), issues["issue_id"].to_numpy()

    def rank(self, text: str) -> pd.DataFrame:
        """Issues ordered by closeness to the text; empty when no word is known."""
        rows = [self.row[w] for w in dict.fromkeys(words_of(text)) if w in self.row]
        if not rows:
            return pd.DataFrame({"issue_id": [], "score": []})
        q = self.word_vectors[rows].sum(axis=0)
        score = self.issue_vectors @ (q / max(np.linalg.norm(q), 1e-9))
        best = np.argsort(-score, kind="stable")
        return pd.DataFrame({"issue_id": self.ids[best], "score": score[best]})
