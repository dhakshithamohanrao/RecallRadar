"""The monitored series of the main method: one failure (issue) on one vehicle group."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recallradar.clustering.assign_new import UNASSIGNED
from recallradar.clustering.merge_issues import merge_similar
from recallradar.evaluation.citations import recall_talk_share
from recallradar.timeseries.build_series import (
    VEHICLE,
    SeriesSet,
    build_series,
    explode_groups,
    usable,
)
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("issue_series")


@dataclass
class Monitor:
    complaints: pd.DataFrame      # usable complaints with their issue
    issues: pd.DataFrame          # monitored issues after merging
    series: SeriesSet             # issue x vehicle group
    vehicle: SeriesSet            # all complaints of a vehicle group
    assigned: pd.DataFrame        # odi_no, issue_id after merging


def share_alerts(series: SeriesSet) -> SeriesSet:
    """Series of one vehicle group and component share their alert (one warning, not five)."""
    series.group = series.keys.groupby([*VEHICLE, "component_group"]).ngroup().to_numpy()
    return series


def build_monitor(complaints: pd.DataFrame, cfg: dict, tag: str = "") -> Monitor:
    folder, c = resolve(cfg["paths"]["processed"]), cfg["clustering"]
    issues = pd.read_parquet(folder / f"issues{tag}.parquet")
    centroids = np.load(folder / f"issue_centroids{tag}.npy")
    assigned = pd.read_parquet(folder / f"complaint_issue{tag}.parquet")
    use = usable(complaints)

    # Which issues are only recall talk is decided on dev complaints, like everything else.
    dev = use[use["received_date"] <= cfg["split"]["dev_end"]]
    talk = recall_talk_share(dev, assigned[assigned["odi_no"].isin(dev["odi_no"])])
    drop = set(talk[talk > c["max_recall_talk"]].index)
    family = merge_similar(issues, centroids, c["merge_min_similarity"])
    assigned = assigned[["odi_no"]].assign(issue_id=assigned["issue_id"].where(~assigned["issue_id"].isin(drop), "recall_talk")
                                           .map(lambda i: family.get(i, i)))
    issues = issues[~issues["issue_id"].isin(drop)].assign(family=lambda d: d["issue_id"].map(family))
    main = issues.sort_values("seed_size", ascending=False).drop_duplicates("family")
    monitored = main.assign(issue_id=main["family"]).drop(columns="family").reset_index(drop=True)
    log.info("%d issues: %d only recall talk, the rest joined into %d", len(family), len(drop), len(monitored))
    return monitor_issues(use, monitored, assigned, cfg)


def monitor_issues(use: pd.DataFrame, monitored: pd.DataFrame, assigned: pd.DataFrame, cfg: dict) -> Monitor:
    """Monthly series of the given issues. use: usable complaints; assigned: their final issue."""
    use = use.assign(issue_id=use["odi_no"].map(assigned.set_index("odi_no")["issue_id"]))
    series = build_series(use[use["issue_id"].isin(monitored["issue_id"])], "issue_id", cfg)
    keep = series.counts.sum(axis=1) >= cfg["detection"]["min_recent"]
    series = SeriesSet(series.keys[keep].reset_index(drop=True), series.months, series.counts[keep], series.severe[keep])
    series.keys["component_group"] = series.keys["issue_id"].map(monitored.set_index("issue_id")["component_group"])
    return Monitor(use, monitored, share_alerts(series), build_series(use.assign(all="all"), "all", cfg), assigned)


def official_series(complaints: pd.DataFrame, cfg: dict) -> SeriesSet:
    """Baseline: the official component instead of an issue."""
    s = build_series(explode_groups(usable(complaints)), "component_group", cfg)
    keep = (s.counts.sum(axis=1) >= cfg["detection"]["min_recent"]) & (s.keys["component_group"] != "Other").to_numpy()
    keys = s.keys[keep].reset_index(drop=True)
    return share_alerts(SeriesSet(keys.assign(issue_id=keys["component_group"]), s.months, s.counts[keep], s.severe[keep]))


def unassigned_pool(monitor: Monitor, cfg: dict) -> SeriesSet:
    """Complaints that fit no known issue, per make and component: a coarse net for new problems."""
    pool = explode_groups(monitor.complaints[monitor.complaints["issue_id"] == UNASSIGNED])
    pool = pool[pool["component_group"] != "Other"].assign(model="(all models)", model_year=pd.NA)
    pool["model_year"] = pool["model_year"].astype("Int64")
    return build_series(pool, "component_group", cfg)
