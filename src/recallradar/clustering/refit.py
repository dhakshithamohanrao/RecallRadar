"""Quarterly refit: group the complaints again every quarter, using only complaints received before it.

The catalogue grows: clusters that resemble a known issue are linked to it, the others become new issues with a
birth date. An issue may raise a warning only from its birth on, although its past complaints are filled in then.
"""
from itertools import pairwise

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from recallradar.clustering.assign_new import UNASSIGNED, assign
from recallradar.clustering.reduce_cluster import cluster_group, unit
from recallradar.timeseries.build_series import usable
from recallradar.utils.logger import get_logger

log = get_logger("refit")


def past_window(complaints: pd.DataFrame, when: pd.Timestamp, years: int) -> pd.DataFrame:
    """Usable English complaints received in the `years` before `when`, never on or after it."""
    c = usable(complaints)
    return c[c["is_english"] & (c["received_date"] < when) & (c["received_date"] >= when - pd.DateOffset(years=years))]


def quarter_clusters(complaints: pd.DataFrame, vectors: np.ndarray, when: pd.Timestamp, cfg: dict, jobs: int = 4) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """(clusters with component and size, unit centroids, members) of one refit."""
    past = past_window(complaints, when, cfg["refit"]["window_years"])
    parts = []
    for group, rows in past[past["component_group"] != "Other"].groupby("component_group"):
        if len(rows) >= 200:
            idx = np.sort(np.random.default_rng(cfg["seed"]).permutation(rows.index.to_numpy())[:cfg["refit"]["max_per_group"]])
            parts.append((group, idx))
    parts.sort(key=lambda p: -len(p[1]))
    with parallel_config("loky", inner_max_num_threads=1):           # every helper needs about 1 GB
        labels = Parallel(n_jobs=jobs)(delayed(cluster_group)(vectors[idx].astype(np.float32), cfg) for _, idx in parts)
    rows, centres, members = [], [], []
    for (group, idx), lab in zip(parts, labels):
        for k in range(lab.max() + 1):
            rows.append({"component_group": group, "seed_size": int((lab == k).sum())})
            centres.append(vectors[idx[lab == k]].astype(np.float32).mean(axis=0))
            members.append(pd.DataFrame({"row": idx[lab == k], "cluster": len(rows) - 1}))
    return pd.DataFrame(rows), unit(np.vstack(centres)), pd.concat(members, ignore_index=True)


def link(clusters: pd.DataFrame, centres: np.ndarray, issues: pd.DataFrame, centroids: np.ndarray, min_similarity: float) -> np.ndarray:
    """Position of the most similar known issue of the same component, or -1 for a new failure."""
    sim = centres @ centroids.T
    sim[clusters["component_group"].to_numpy()[:, None] != issues["component_group"].to_numpy()[None, :]] = -1
    best = sim.argmax(axis=1)
    return np.where(sim.max(axis=1) >= min_similarity, best, -1)


def grow_catalogue(issues: pd.DataFrame, centroids: np.ndarray, clusters: pd.DataFrame, centres: np.ndarray, when: pd.Timestamp,
                   min_similarity: float) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Add the clusters that resemble nothing known. Largest first, so near twins of one refit are joined too.

    Returns (issues, centroids, issue position of every cluster)."""
    issues, centroids, where = issues.copy(), centroids.copy(), np.zeros(len(clusters), dtype=int)
    for k in clusters["seed_size"].sort_values(ascending=False).index:
        hit = link(clusters.loc[[k]], centres[[k]], issues, centroids, min_similarity)[0]
        if hit < 0:
            new = {"issue_id": f"N{when:%y%m}-{k:04d}", "component_group": clusters.at[k, "component_group"], "seed_size": clusters.at[k, "seed_size"], "born": when}
            issues = pd.concat([issues, pd.DataFrame([new])], ignore_index=True)
            centroids = np.vstack([centroids, centres[k]])
            hit = len(issues) - 1
        where[k] = hit
    return issues, centroids, where


def assign_growing(complaints: pd.DataFrame, vectors: np.ndarray, issues: pd.DataFrame, centroids: np.ndarray, quarters: list[pd.Timestamp],
                   min_similarity: float) -> pd.DataFrame:
    """Every complaint joins the nearest issue that is known in the quarter it arrives. When new issues are born, only complaints
    without an issue are looked at again, so earlier decisions never change."""
    received = complaints["received_date"].to_numpy()
    label = np.full(len(complaints), UNASSIGNED, dtype=object)
    edges = [pd.Timestamp.min, *quarters, pd.Timestamp.max]
    for number, (start, end) in enumerate(pairwise(edges)):
        known = (issues["born"] <= start).to_numpy() if number else issues["born"].eq(issues["born"].min()).to_numpy()
        fresh = (issues["born"] == start).to_numpy()
        for rows, allowed in ((np.flatnonzero((received < np.datetime64(start)) & (label == UNASSIGNED)) if fresh.any() else [], fresh),
                              (np.flatnonzero((received >= np.datetime64(start)) & (received < np.datetime64(end))), known)):
            if len(rows):
                a = assign(complaints.iloc[rows], vectors[rows], issues[allowed].reset_index(drop=True), centroids[allowed], min_similarity)
                label[rows] = a["issue_id"].to_numpy()
    return pd.DataFrame({"odi_no": complaints["odi_no"].to_numpy(), "issue_id": label})
