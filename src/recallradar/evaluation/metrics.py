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
