"""Give every complaint, also later ones, to the nearest existing issue or to the unassigned pool."""
import numpy as np
import pandas as pd

UNASSIGNED = "unassigned"


def assign(complaints: pd.DataFrame, vectors: np.ndarray, issues: pd.DataFrame, centroids: np.ndarray,
           min_similarity: float, chunk: int = 20_000) -> pd.DataFrame:
    """odi_no, issue_id, similarity. A complaint can only join an issue of a component it names;
    complaints without a known component (Other) may join any issue."""
    groups = issues["component_group"].unique()
    allowed_issue = np.array([[g == ig for ig in issues["component_group"]] for g in groups])
    named = np.array([[g in gs for g in groups] for gs in complaints["component_groups"].str.split("|")])
    best, sim = np.zeros(len(complaints), dtype=int), np.zeros(len(complaints), dtype=np.float32)
    for i in range(0, len(complaints), chunk):
        s = slice(i, i + chunk)
        scores = vectors[s].astype(np.float32) @ centroids.T
        allowed = (named[s].astype(int) @ allowed_issue.astype(int)) > 0
        allowed[~named[s].any(axis=1)] = True
        scores[~allowed] = -1
        best[s] = scores.argmax(axis=1)
        sim[s] = scores.max(axis=1)
    ids = issues["issue_id"].to_numpy()
    return pd.DataFrame({"odi_no": complaints["odi_no"].to_numpy(),
                         "issue_id": np.where(sim >= min_similarity, ids[best], UNASSIGNED),
                         "nearest_issue": ids[best], "similarity": sim})
