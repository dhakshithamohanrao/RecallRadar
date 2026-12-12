"""Investigations: open date and, when there is one, the recall campaign it led to."""
import pandas as pd

from recallradar.ingestion.raw_files import parse_dates, parse_years, read_flat
from recallradar.utils.paths import resolve

N_FIELDS = 11
COLUMNS = {1: "investigation_id", 2: "make", 3: "model", 4: "model_year", 5: "component_raw",
           7: "open_date", 9: "campaign_no", 10: "subject"}


def load_investigations(cfg: dict) -> pd.DataFrame:
    df = read_flat(resolve(cfg["paths"]["raw"]) / "FLAT_INV.txt", N_FIELDS, COLUMNS)
    df["investigation_id"] = df["investigation_id"].str.strip()
    df["open_date"] = parse_dates(df["open_date"])
    df["model_year"] = parse_years(df["model_year"])
    return df
