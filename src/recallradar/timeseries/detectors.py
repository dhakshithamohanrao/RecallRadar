"""Anomaly detectors on one interface: counts (series, months) in, one score per month out.

Every detector may only use months up to and including the month it scores. Scores are
"bigger is more abnormal" and NaN while there is not a full year of history yet.
"""
import numpy as np
from scipy.special import gammaln
from scipy.stats import nbinom, poisson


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


def _tail(recent: np.ndarray, size: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """-log10 of the chance of `recent` or more under a negative binomial. Only computed from two complaints up."""
    out = np.where(np.isfinite(mean), 0.0, np.nan)
    ok = np.isfinite(mean) & (recent >= 2)
    size, mean = np.broadcast_to(size, recent.shape)[ok], mean[ok]
    out[ok] = np.minimum(-nbinom.logsf(recent[ok] - 1, size, size / (size + mean)) / np.log(10), 300)
    return out


def dispersion(recent: np.ndarray, expected: np.ndarray, code: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Size parameter of the negative binomial per component, learned from earlier years only.

    Complaint counts vary more than a Poisson count (news, batches of reports): variance = mean + mean^2 / size."""
    out = np.full(recent.shape, 5.0)
    over, square = np.zeros((code.max() + 1, len(year))), np.zeros((code.max() + 1, len(year)))
    mean = np.maximum(expected, 0.5)
    np.add.at(over, code, np.nan_to_num((recent - mean) ** 2 - mean))
    np.add.at(square, code, np.nan_to_num(mean ** 2))
    for y in np.unique(year):
        past = year < y
        if square[:, past].sum() > 0:
            size = square[:, past].sum(axis=1) / np.maximum(over[:, past].sum(axis=1), 1e-9)
            out[:, year == y] = np.clip(size, 0.2, 100)[code][:, None]
    return out


def negbin_score(recent: np.ndarray, expected: np.ndarray, size: np.ndarray, floor: float = 0.5) -> np.ndarray:
    return _tail(recent, size, np.maximum(expected, floor))


def pooled_score(recent: np.ndarray, before: np.ndarray, usual: np.ndarray, effort: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Partial pooling: a thin series borrows from other cars (gamma-Poisson model, closed form).

    usual: complaints per month that other cars with the same failure would suggest; `strength` is how many
    complaints of own history this belief is worth. effort: the last months in units of normal months."""
    rate = np.maximum(usual, 1e-3)
    shape, months = strength + before, strength / rate + 12
    return _tail(recent, shape, shape / months * effort)


def change_point_score(counts: np.ndarray, hazard: float = 1 / 60, longest: int = 48, young: int = 6,
                       shape: float = 0.5, rate: float = 1.0) -> np.ndarray:
    """Bayesian online change-point detection (Adams and MacKay 2007) for Poisson counts.

    Keeps the chance of every possible age of the current level. Score: how sure is it that the level rose
    within the last `young` months. Works month by month, so it never sees the future."""
    n, months = counts.shape
    chance = np.zeros((n, longest + 1), dtype=np.float32)
    chance[:, 0] = 1
    a, b = np.full((n, longest + 1), shape, dtype=np.float32), np.full((1, longest + 1), rate, dtype=np.float32)
    out, total = np.full(counts.shape, np.nan), np.cumsum(counts, axis=1)
    for t in range(months):
        x = counts[:, t:t + 1]
        fit = np.exp(gammaln(a + x) - gammaln(a) - gammaln(x + 1) + a * np.log(b / (b + 1)) - x * np.log(b + 1)) * chance
        new = np.empty_like(chance)
        new[:, 0] = hazard * fit.sum(axis=1)
        new[:, 1:] = (1 - hazard) * fit[:, :-1]
        new[:, -1] += (1 - hazard) * fit[:, -1]
        chance = new / np.maximum(new.sum(axis=1, keepdims=True), 1e-30)
        a = np.concatenate([np.full((n, 1), shape, dtype=np.float32), (a + x)[:, :-1]], axis=1).astype(np.float32)
        b = np.concatenate([np.full((1, 1), rate, dtype=np.float32), (b + 1)[:, :-1]], axis=1)
        if t >= 12:
            lately = (total[:, t] - total[:, t - 3]) / 3
            older = total[:, t - 3] / (t - 2)
            sure = np.clip(chance[:, 1:young + 1].sum(axis=1), 0, 1 - 1e-6)
            out[:, t] = np.where(lately > older, -np.log10(1 - sure), 0)
    return out
