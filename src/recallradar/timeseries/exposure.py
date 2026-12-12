"""What would be normal this month? Corrections for cars on the road and for the time of year.

NHTSA does not publish how many cars are on the road. The proxy is the car's other complaints: when all
of them rise (more cars sold, the model in the news), a rise of one failure is less surprising.
"""
import numpy as np
import pandas as pd

from recallradar.timeseries.build_series import VEHICLE, SeriesSet
from recallradar.timeseries.detectors import rolling_sum

SPAN, WINDOW = 3, 12


def recent_and_before(counts: np.ndarray, span: int = SPAN, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """(complaints in the last `span` months, complaints in the `window` months before those)."""
    recent, before = rolling_sum(counts, span), np.full(counts.shape, np.nan)
    before[:, span + window - 1:] = rolling_sum(counts, window)[:, window - 1:-span]
    return recent, before


def vehicle_rows(series: SeriesSet, vehicle: SeriesSet) -> np.ndarray:
    """Row of the vehicle group of every series."""
    v = vehicle.keys[VEHICLE].assign(_v=np.arange(len(vehicle.keys)))
    return series.keys[VEHICLE].merge(v, on=VEHICLE, how="left")["_v"].to_numpy()


def exposure_ratio(series: SeriesSet, vehicle: SeriesSet, prior: float = 3.0, limit: float = 3.0) -> np.ndarray:
    """How much the OTHER complaints about the same car grew. `prior` pulls cars with few complaints to 1."""
    recent, before = recent_and_before(vehicle.counts[vehicle_rows(series, vehicle)] - series.counts)
    return np.clip((recent + prior) / (before * SPAN / WINDOW + prior), 1 / limit, limit)


def seasonal_factor(series: SeriesSet, years: int = 5) -> np.ndarray:
    """Per component and month: usual complaints of the last `span` months, relative to a normal month.

    Learned from the up to `years` full calendar years before each month's year; 1 while there are fewer than two."""
    code, _ = pd.factorize(series.keys["component_group"])
    total = np.zeros((code.max() + 1, series.counts.shape[1]))
    np.add.at(total, code, series.counts)
    year, month = np.array([m.year for m in series.months]), np.array([m.month for m in series.months])
    factor = np.ones(total.shape)
    for y in np.unique(year):
        past = [p for p in np.unique(year) if y - years <= p < y and (year == p).sum() == 12]
        if len(past) < 2:
            continue
        shape = np.stack([(total[:, year == p] + 1) / (total[:, year == p] + 1).mean(axis=1, keepdims=True) for p in past]).mean(axis=0)
        now = np.flatnonzero(year == y)
        factor[:, now] = np.mean([shape[:, (month[now] - 1 - back) % 12] for back in range(SPAN)], axis=0)
    return factor[code]
