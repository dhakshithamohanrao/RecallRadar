"""Anomaly detectors on one interface: counts (series, months) in, one score per month out.

Every detector may only use months up to and including the month it scores. Scores are
"bigger is more abnormal" and NaN while there is not a full year of history yet.
"""
import numpy as np
from scipy.stats import poisson


def trailing_mean(counts: np.ndarray, window: int = 12, floor: float = 0.5) -> np.ndarray:
    """Expected count: the mean of the previous `window` months, never the month itself."""
    total = np.cumsum(np.pad(counts.astype(float), ((0, 0), (1, 0))), axis=1)
    expected = np.full(counts.shape, np.nan)
    expected[:, window:] = (total[:, window:-1] - total[:, :-window - 1]) / window
    return np.maximum(expected, floor)


def ratio_score(counts: np.ndarray, window: int = 12, floor: float = 0.5) -> np.ndarray:
    """Baseline A: how many times the expected count."""
    return counts / trailing_mean(counts, window, floor)


def poisson_score(counts: np.ndarray, window: int = 12, floor: float = 0.5) -> np.ndarray:
    """-log10 of the chance of this many complaints or more at the normal rate."""
    return -poisson.logsf(counts - 1, trailing_mean(counts, window, floor)) / np.log(10)
