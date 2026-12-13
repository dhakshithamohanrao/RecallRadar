"""Does a recall describe the same failure as an issue, and do the complaints of an issue belong together?

A small cross-encoder reads two texts together and gives a score. It is compared with the plain similarity of meaning
on hand-checked cases. A score replaces the simple method only if it wins there.
"""
import numpy as np
from scipy.stats import rankdata


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    """Chance that a true case scores higher than a false one (0.5 = guessing)."""
    score, truth = np.asarray(score, float), np.asarray(truth, bool)
    p, n = truth.sum(), (~truth).sum()
    return float((rankdata(score)[truth].sum() - p * (p + 1) / 2) / (p * n))


def auc_range(score, truth, runs: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    score, truth, rng, out = np.asarray(score, float), np.asarray(truth, bool), np.random.default_rng(seed), []
    while len(out) < runs:
        i = rng.integers(0, len(truth), len(truth))
        if 0 < truth[i].sum() < len(i):
            out.append(auc(score[i], truth[i]))
    return auc(score, truth), *np.percentile(out, [2.5, 97.5])


def leave_one_out(score, truth) -> float:
    """Share of cases judged right when the cut-off is learned from all other cases."""
    score, truth, right = np.asarray(score, float), np.asarray(truth, bool), 0
    for i in range(len(score)):
        rest = np.arange(len(score)) != i
        cuts = np.unique(score[rest])
        best = cuts[np.argmax([np.mean((score[rest] >= c) == truth[rest]) for c in cuts])]
        right += (score[i] >= best) == truth[i]
    return right / len(score)


def reader_scores(reader, questions: list[str], candidates: list[list[str]], keep: int = 3) -> np.ndarray:
    """Mean of the best `keep` scores of each question against its texts."""
    pairs = [(q, t) for q, texts in zip(questions, candidates) for t in texts]
    s, out, at = reader.predict(pairs, batch_size=256, show_progress_bar=False), [], 0
    for texts in candidates:
        out.append(np.sort(s[at:at + len(texts)])[-keep:].mean())
        at += len(texts)
    return np.array(out)
