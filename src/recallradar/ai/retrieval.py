"""Search in complaints: by words (BM25), by meaning (embeddings), both together, and with a second careful reading.

The careful reader is a small cross-encoder that scores "does this text answer this question" for a short list only.
"""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from recallradar.utils.paths import resolve

NUMBER = re.compile(r"\b\d{2}[ -]?[VE][ -]?\d{3}(?:000)?\b", re.IGNORECASE)


def without_numbers(text: str) -> str:
    """Remove recall numbers, otherwise a search test could be passed by matching the number."""
    return re.sub(r"\s+", " ", NUMBER.sub(" ", text)).strip()


class WordIndex:
    """BM25, the standard for keyword search."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.vectorizer = CountVectorizer(stop_words="english", token_pattern=r"[a-zA-Z][a-zA-Z]+", min_df=2, dtype=np.float32)
        n = self.vectorizer.fit_transform(texts).tocsr()
        length, df = np.asarray(n.sum(axis=1)).ravel(), np.bincount(n.indices, minlength=n.shape[1])
        idf = np.log(1 + (n.shape[0] - df + 0.5) / (df + 0.5))
        row = np.repeat(np.arange(n.shape[0]), np.diff(n.indptr))
        n.data = (idf[n.indices] * n.data * (k1 + 1) / (n.data + k1 * (1 - b + b * length[row] / length.mean()))).astype(np.float32)
        self.matrix = n.tocsc()

    def scores(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        return np.asarray((self.matrix @ sparse.csc_matrix((np.ones(q.nnz, np.float32), q.indices, [0, q.nnz]), shape=(self.matrix.shape[1], 1))).todense()).ravel()


def top(scores: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(scores))
    best = np.argpartition(-scores, n - 1)[:n]
    return best[np.argsort(-scores[best], kind="stable")]


def fuse(lists: list[np.ndarray], weights: list[float], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: what is high on any list moves up, without comparing unlike scores."""
    points: dict[int, float] = {}
    for found, w in zip(lists, weights):
        for rank, i in enumerate(found):
            points[int(i)] = points.get(int(i), 0.0) + w / (k + rank + 1)
    return np.array(sorted(points, key=points.get, reverse=True), dtype=int)


def load_reader(cfg: dict):
    """The small cross-encoder (88 MB, stored next to the project). Runs on this computer only."""
    import torch
    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(str(resolve(cfg["ai"]["reader_model"])), device=device, max_length=384)


def read_again(reader, query: str, found: np.ndarray, texts: list[str], n: int) -> np.ndarray:
    """Reorder the first n results by the careful reader; the rest keeps its order."""
    head = found[:n]
    s = reader.predict([(query, texts[i]) for i in head], batch_size=128, show_progress_bar=False)
    return np.concatenate([head[np.argsort(-s, kind="stable")], found[n:]])


def search_scores(found: np.ndarray, relevant: set, n: int = 10) -> dict:
    hits = np.array([i in relevant for i in found[:n]])
    return {"hit": float(hits.any()), "first_place": float(1 / (hits.argmax() + 1)) if hits.any() else 0.0,
            "share_right": float(hits.mean()), "found_100": len(relevant & set(found[:100].tolist())) / min(len(relevant), 100)}
