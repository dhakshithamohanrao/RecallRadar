"""How sure is a warning? Ranking measures, calibration, ranges and related warnings.

Everything here works on plain arrays, so the same code grades any score. Nothing looks into the future:
a calibration for year Y only learns from months whose 12-month outcome was known on 1 January of Y.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

GAP = 2          # months of year Y-1 are only judged in year Y, so a year learns from years up to Y-2


def precision_at_k(score: np.ndarray, label: np.ndarray, k: int) -> float:
    """Share of the k highest scores whose outcome was positive."""
    top = np.argsort(-score, kind="stable")[:k]
    return float(label[top].mean()) if len(top) else np.nan


def ndcg_at_k(score: np.ndarray, label: np.ndarray, k: int) -> float:
    """1 when all positives that fit are on top, 0 when none is in the first k. Earlier places count more."""
    gain = 1 / np.log2(np.arange(2, k + 2))
    top = label[np.argsort(-score, kind="stable")[:k]]
    best = np.sort(label)[::-1][:k]
    return float((top * gain[:len(top)]).sum() / (best * gain[:len(best)]).sum()) if best.any() else np.nan


def monthly(score: np.ndarray, label: np.ndarray, month: np.ndarray, k: int = 20) -> pd.DataFrame:
    """Precision and NDCG among the candidates of each month, as the monthly list would see them."""
    rows = []
    for m in np.unique(month):
        i = month == m
        rows.append({"month": m, "candidates": int(i.sum()), "positives": int(label[i].sum()),
                     "precision": precision_at_k(score[i], label[i], k), "ndcg": ndcg_at_k(score[i], label[i], k)})
    return pd.DataFrame(rows)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the average gap between stated chance and observed share, in bins of equal size."""
    order = np.argsort(p, kind="stable")
    return float(sum(abs(p[c].mean() - y[c].mean()) * len(c) for c in np.array_split(order, bins)) / len(p))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    order = np.argsort(p, kind="stable")
    return pd.DataFrame([{"stated": p[c].mean(), "observed": y[c].mean(), "n": len(c)} for c in np.array_split(order, bins)])


def fit_calibrator(score: np.ndarray, y: np.ndarray, method: str):
    """A function from raw score to chance. 'isotonic' keeps the order, 'platt' is a logistic curve on the log-odds."""
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score, y)
        return iso.predict
    logit = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(penalty=None).fit(logit[:, None], y)
    return lambda s: lr.predict_proba(np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))[:, None])[:, 1]


def calibrate_for(score: np.ndarray, y: np.ndarray, year: np.ndarray, new_score: np.ndarray, new_year: np.ndarray,
                  method: str, first: int | None = None) -> np.ndarray:
    """Chance for new rows of year Y, learned only from the known rows (score, y, year) of years <= Y-2.

    Years with nothing that old learn from the first year of data, whose outcome was not fully known yet."""
    if method == "raw":
        return new_score.astype(float)
    out, first = np.full(len(new_score), np.nan), first or year.min()
    for yr in np.unique(new_year):
        learn = year <= max(yr - GAP, first)
        out[new_year == yr] = fit_calibrator(score[learn], y[learn], method)(new_score[new_year == yr])
    return out


def walk_forward_calibrate(score: np.ndarray, y: np.ndarray, year: np.ndarray, method: str, first: int | None = None) -> np.ndarray:
    """Chance for every known row, each year calibrated on the rows of years <= Y-2."""
    return calibrate_for(score, y, year, score, year, method, first)


def venn_abers(cal_score: np.ndarray, cal_y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inductive Venn-Abers: two isotonic fits, once pretending the new case was negative and once positive.

    The true chance lies between the two answers (p0, p1) under the usual exchangeability assumption; the gap is
    small when the calibration set is large and the score is in a well-filled region."""
    lo, hi = np.empty(len(score)), np.empty(len(score))
    for i, s in enumerate(score):
        xs = np.append(cal_score, s)
        for label, out in ((0, lo), (1, hi)):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(xs, np.append(cal_y, label))
            out[i] = iso.predict([s])[0]
    return lo, hi


def yearly_misses(chance: np.ndarray, y: np.ndarray, year: np.ndarray, groups: int = 5) -> pd.DataFrame:
    """How far the stated chance was from what happened, per year and per fifth of the chances of that year."""
    rows = []
    for yr in np.unique(year):
        i = np.flatnonzero(year == yr)
        for g in np.array_split(i[np.argsort(chance[i], kind="stable")], groups):
            rows.append({"year": yr, "stated": chance[g].mean(), "observed": y[g].mean(), "miss": abs(y[g].mean() - chance[g].mean())})
    return pd.DataFrame(rows)


def conformal_width(misses: np.ndarray, level: float = 0.9) -> float:
    """Split-conformal size of a range: the miss that at least `level` of the past misses stay under, with the usual +1 correction."""
    n = len(misses)
    k = int(np.ceil((n + 1) * level))
    return float(np.sort(misses)[k - 1]) if k <= n else float(np.max(misses))


def merged(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """One chance from a Venn-Abers pair (the log-loss optimal choice)."""
    return hi / (1 - lo + hi)


def sister_models(recalls: pd.DataFrame, before: pd.Timestamp, min_shared: int = 2) -> set[tuple]:
    """Pairs of (make, model) that were named together in at least `min_shared` recalls before a date: they share parts."""
    r = recalls[recalls["recall_date"] < before][["campaign_no", "make", "model"]].drop_duplicates()
    r = r.assign(car=list(zip(r["make"], r["model"])))
    j = r.merge(r, on="campaign_no")
    j = j[j["car_x"] < j["car_y"]]
    n = j.groupby(["car_x", "car_y"]).size()
    return {pair for pair, c in n.items() if c >= min_shared}


def related_warnings(alerts: pd.DataFrame, recalls: pd.DataFrame, months: int = 6, only_before: bool = False) -> pd.DataFrame:
    """For each warning, warnings on sister models about the same issue within `months`.

    Sister models are taken from recalls before 1 January of the warning's year. With only_before, only warnings
    that were already known at the warning date count (same month or earlier), so the result can be graded."""
    rows, a = [], alerts.assign(car=list(zip(alerts["make"], alerts["model"])), year=alerts["alert_date"].dt.year)
    for year, part in a.groupby("year"):
        sisters = sister_models(recalls, pd.Timestamp(f"{year}-01-01"))
        j = part.merge(a, on="issue_id", suffixes=("", "_other"))
        j = j[[(min(x, y), max(x, y)) in sisters for x, y in zip(j["car"], j["car_other"])]]
        gap = (j["alert_date_other"] - j["alert_date"]).dt.days / 30.44
        keep = (gap <= 0) & (gap >= -months) if only_before else gap.abs() <= months
        rows.append(j.loc[keep, ["alert_id", "alert_id_other"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["alert_id", "alert_id_other"])
