"""Clean tables and the pairs of events and series that grade the alerts."""
import pandas as pd

from recallradar.evaluation.match_recalls import match_events
from recallradar.utils.paths import resolve


def load_tables(cfg: dict) -> dict[str, pd.DataFrame]:
    folder = resolve(cfg["paths"]["interim"])
    return {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("complaints", "recalls", "investigations")}


def event_pairs(tables: dict, keys: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recall-series pairs, recall and investigation pairs)."""
    size = cfg["series"]["year_bin"]
    rec = match_events(tables["recalls"], keys, "campaign_no", "recall_date", size)
    inv = match_events(tables["investigations"], keys, "investigation_id", "open_date", size)
    return rec, pd.concat([rec, inv], ignore_index=True)
