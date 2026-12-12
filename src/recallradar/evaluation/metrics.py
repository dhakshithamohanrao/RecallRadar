"""Headline numbers: coverage, lead time, false alarm rate and bootstrap intervals."""
import numpy as np
import pandas as pd


def bootstrap_ci(values, stat=np.mean, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% percentile interval by resampling the items (recalls or alerts)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    stats = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def summarise(outcomes: pd.DataFrame, confirmed: pd.Series, n_months: int,
              n_boot: int = 1000, detectable: set | None = None) -> dict:
    """outcomes: one row per recall; confirmed: one value per alert with a known outcome.

    detectable: recalls that had enough complaints beforehand. Many recalls start from
    manufacturer data and no complaint-based system could have seen them.
    """
    early = outcomes["outcome"].eq("early")
    lead = outcomes.loc[early, "lead_weeks"]
    false = ~confirmed.astype(bool)
    row = {"recalls": len(outcomes), "early": int(early.sum()),
           "late": int(outcomes["outcome"].eq("late").sum()),
           "missed": int(outcomes["outcome"].eq("missed").sum()),
           "coverage": early.mean(),
           "median_lead_weeks": lead.median() if len(lead) else np.nan,
           "alerts": len(confirmed), "alerts_per_month": len(confirmed) / n_months,
           "false_alarm_rate": false.mean() if len(false) else np.nan}
    if detectable is not None:
        seen = outcomes["campaign_no"].isin(detectable)
        row["detectable"] = int(seen.sum())
        row["coverage_detectable"] = early[seen].mean()
    if n_boot:
        row["coverage_low"], row["coverage_high"] = bootstrap_ci(early, n=n_boot)
        row["lead_low"], row["lead_high"] = bootstrap_ci(lead, np.median, n_boot)
        row["far_low"], row["far_high"] = bootstrap_ci(false, n=n_boot)
    return row


def cluster_bootstrap_ci(values, clusters, n: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% interval of the mean when items of one cluster (here: one make) are not independent.
    Whole clusters are drawn, so one manufacturer with many similar recalls cannot fake certainty."""
    g = pd.DataFrame({"v": np.asarray(values, dtype=float), "c": np.asarray(clusters)}).groupby("c")["v"].agg(["sum", "size"])
    pick = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    means = g["sum"].to_numpy()[pick].sum(axis=1) / g["size"].to_numpy()[pick].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def mcnemar(a, b) -> tuple[int, int, float]:
    """Two methods on the same recalls: (only a caught it, only b caught it, exact p-value)."""
    from scipy.stats import binomtest
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    return only_a, only_b, 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)


def holm(p_values) -> np.ndarray:
    """Holm correction: with many comparisons, one of them looks good by accident."""
    p = np.asarray(p_values, dtype=float)
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out
