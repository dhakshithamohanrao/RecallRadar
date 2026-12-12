"""Join issues that describe the same failure (dim headlights came out as three issues)."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


def merge_similar(issues: pd.DataFrame, centroids: np.ndarray, min_similarity: float) -> pd.Series:
    """issue_id -> family id, the ID of the largest member. Average linkage, within a component."""
    family = pd.Series(issues["issue_id"].to_numpy(), index=issues["issue_id"])
    for _, g in issues.reset_index(drop=True).groupby("component_group"):
        if len(g) < 2:
            continue
        groups = fcluster(linkage(centroids[g.index], "average", metric="cosine"), 1 - min_similarity, "distance")
        for k in np.unique(groups):
            m = g[groups == k]
            family[m["issue_id"]] = m.loc[m["seed_size"].idxmax(), "issue_id"]
    return family
