"""Which problems are new, growing or fading, measured as a share of all complaints so that a busy year does not count."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from recallradar.alerts.alert_rules import passes_fdr

STATES = ["new", "growing", "steady", "fading", "quiet"]


def issue_months(issue: pd.Series, when: pd.Series) -> pd.DataFrame:
    """Complaints per issue (rows) and month (columns)."""
    return pd.crosstab(issue, when.dt.to_period("M"))


def states(counts: pd.DataFrame, total: pd.Series, end: pd.Period, level: float = 0.05, change: float = 1.5, least: int = 10) -> pd.DataFrame:
    """State of every issue at the end of month `end`: the last 12 months against the 24 months before them.

    new: fewer than 5 complaints in those 24 months. growing / fading: the share changed by the factor `change` or more and
    chance does not explain it (binomial test, corrected for testing many issues). Uses nothing after `end`.
    """
    now = [end - k for k in range(12)]
    past = [end - k for k in range(12, 36)]
    pick = lambda table, months: table.reindex(columns=months, fill_value=0).sum(axis=1).to_numpy()
    a, b = pick(counts, now), pick(counts, past)
    na, nb = total.reindex(now, fill_value=0).sum(), total.reindex(past, fill_value=0).sum()
    ratio = ((a + 0.5) / na) / ((b + 0.5) / nb)
    p = np.array([binomtest(int(x), int(x + y), na / (na + nb)).pvalue if x + y else 1.0 for x, y in zip(a, b)])
    sure = passes_fdr(-np.log10(np.maximum(p, 1e-300))[:, None], np.ones((len(p), 1), bool), level)[:, 0]
    state = np.select([(a >= least) & (b < 5), sure & (ratio >= change) & (a >= least), sure & (ratio <= 1 / change) & (b >= least), a + b / 2 < least],
                      ["new", "growing", "fading", "quiet"], "steady")
    return pd.DataFrame({"issue_id": counts.index, "last_12m": a, "before_per_year": b / 2, "change": ratio, "p": p, "state": state})
