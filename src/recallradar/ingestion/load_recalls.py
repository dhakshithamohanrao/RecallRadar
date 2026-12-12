"""Recalls: two flat files -> one row per campaign, make and model with a model-year range."""
import pandas as pd

from recallradar.ingestion.raw_files import parse_dates, parse_years, read_flat
from recallradar.utils.paths import resolve

N_FIELDS = 29
FILES = ("FLAT_RCL_PRE_2010.txt", "FLAT_RCL_POST_2010.txt")
COLUMNS = {2: "campaign_no", 3: "make", 4: "model", 5: "model_year", 7: "component_raw",
           11: "product_type", 12: "units_affected", 14: "influenced_by", 16: "recall_date",
           20: "defect_text"}


def load_recalls(cfg: dict) -> pd.DataFrame:
    """Raw recall rows (one per campaign, model, model year and component)."""
    raw = resolve(cfg["paths"]["raw"])
    df = pd.concat([read_flat(raw / f, N_FIELDS, COLUMNS) for f in FILES], ignore_index=True)
    df["recall_date"] = parse_dates(df["recall_date"])
    df["model_year"] = parse_years(df["model_year"])
    df["units_affected"] = pd.to_numeric(df["units_affected"], errors="coerce")
    return df


def year_ranges(df: pd.DataFrame, keys: list[str], first: list[str]) -> pd.DataFrame:
    """Collapse model-year rows into year_from / year_to per key (missing = any year)."""
    g = df.groupby(keys, sort=True, dropna=False)
    out = g.agg(year_from=("model_year", "min"), year_to=("model_year", "max"),
                component_groups=("component_group", lambda s: "|".join(sorted(set(s)))),
                **{c: (c, "first") for c in first})
    return out.reset_index()
