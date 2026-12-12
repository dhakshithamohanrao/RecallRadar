"""Group complaints into issues: UMAP, then HDBSCAN, inside each component group.

Fitted on dev-period complaints only. UMAP first, because density-based clustering does not work
in 384 dimensions, where all points are about equally far apart. HDBSCAN leaves complaints that
belong to no dense group as noise (-1); they are never forced into an issue.
"""
import numpy as np
import pandas as pd

from recallradar.timeseries.build_series import usable
from recallradar.utils.logger import get_logger

log = get_logger("reduce_cluster")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def cluster_group(X: np.ndarray, cfg: dict) -> np.ndarray:
    """Cluster labels for one component group, -1 for noise."""
    import hdbscan
    import umap
    c = cfg["clustering"]
    size = c["min_cluster_size"] if len(X) >= c["small_group"] else c["min_cluster_size"] // 2
    reduced = umap.UMAP(n_components=c["umap_components"], n_neighbors=15, min_dist=0.0,
                        metric=c["umap_metric"], random_state=cfg["seed"]).fit_transform(X)
    return hdbscan.HDBSCAN(min_cluster_size=size, min_samples=c["min_samples"],
                           cluster_selection_method="leaf").fit_predict(reduced)


def fit_issues(complaints: pd.DataFrame, vectors: np.ndarray, cfg: dict,
               prefix: str = "") -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """(issues, one unit-length centroid per issue, members found by HDBSCAN)."""
    s, c = cfg["split"], cfg["clustering"]
    dev = usable(complaints)
    dev = dev[dev["is_english"] & dev["received_date"].between(s["dev_start"], s["dev_end"])]
    issues, centroids, members = [], [], []
    for number, (group, rows) in enumerate(dev[dev["component_group"] != "Other"].groupby("component_group")):
        idx = rows.index.to_numpy()
        if len(idx) < 200:
            continue
        rng = np.random.default_rng(cfg["seed"])
        idx = np.sort(rng.permutation(idx)[:c["max_per_group"]])
        X = vectors[idx].astype(np.float32)
        labels = cluster_group(X, cfg)
        n = labels.max() + 1
        log.info("%-29s %6s complaints -> %3d issues, %2.0f%% noise", group, f"{len(idx):,}", n,
                 100 * (labels < 0).mean())
        for k in range(n):
            issue_id = f"{prefix}{number:02d}-{k:03d}"
            issues.append({"issue_id": issue_id, "component_group": group, "seed_size": int((labels == k).sum())})
            centroids.append(X[labels == k].mean(axis=0))
            members.append(pd.DataFrame({"odi_no": complaints["odi_no"].to_numpy()[idx[labels == k]],
                                         "issue_id": issue_id}))
    return pd.DataFrame(issues), unit(np.vstack(centroids)), pd.concat(members, ignore_index=True)
