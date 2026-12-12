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


def _z(value: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Distance from the expected count in Poisson standard deviations."""
    return (value - expected) / np.sqrt(expected)


def ewma_score(counts: np.ndarray, window: int = 12, floor: float = 0.5, weight: float = 0.4) -> np.ndarray:
    """EWMA control chart: a weighted average of recent months against the trailing mean.
    Reacts to growth that lasts several months, less to a single peak."""
    smooth, level = np.zeros(counts.shape), counts[:, 0].astype(float)
    for t in range(counts.shape[1]):
        level = weight * counts[:, t] + (1 - weight) * level
        smooth[:, t] = level
    return _z(smooth, trailing_mean(counts, window, floor)) / np.sqrt(weight / (2 - weight))


def cusum_score(counts: np.ndarray, window: int = 12, floor: float = 0.5, slack: float = 0.5) -> np.ndarray:
    """CUSUM: adds up every month's excess over the trailing mean, so slow growth also shows."""
    z = np.nan_to_num(_z(counts, trailing_mean(counts, window, floor)))
    out, total = np.full(counts.shape, np.nan), np.zeros(len(counts))
    for t in range(window, counts.shape[1]):
        total = np.maximum(0, total + z[:, t] - slack)
        out[:, t] = total
    return out


DETECTORS = {"Poisson": poisson_score, "EWMA": ewma_score, "CUSUM": cusum_score}


def rolling_sum(counts: np.ndarray, span: int) -> np.ndarray:
    """Complaints in the last `span` months, including the current one."""
    total = np.cumsum(np.pad(counts, ((0, 0), (span, 0))), axis=1)
    return total[:, span:] - total[:, :-span]


def window_poisson_score(counts: np.ndarray, span: int = 3, window: int = 12, floor: float = 0.5) -> np.ndarray:
    """Poisson test on the last `span` months against the `window` months before them.

    Issue series are thin, and one month of them is too little to tell growth from noise."""
    recent = rolling_sum(counts, span)
    before = np.full(counts.shape, np.nan)
    mean = trailing_mean(counts, window, 0.0)
    before[:, span - 1:] = mean[:, :counts.shape[1] - span + 1] if span > 1 else mean
    expected = np.maximum(before * span, floor)
    return -poisson.logsf(recent - 1, expected) / np.log(10)
