"""Complaints: FLAT_CMPL.txt -> one row per complaint and component, needed columns only."""
import pandas as pd

from recallradar.ingestion.raw_files import parse_dates, parse_years, read_flat
from recallradar.utils.paths import resolve

N_FIELDS = 51
# 1-based NHTSA fields. Never add 13-15 (city, state, VIN), 41-45 (dealer), 51 (operator name).
COLUMNS = {1: "complaint_id", 2: "odi_no", 4: "make", 5: "model", 6: "model_year", 7: "crash",
           8: "incident_date", 9: "fire", 10: "injured", 11: "deaths", 12: "component_raw",
           17: "received_date", 20: "text", 46: "product_type"}


def load_complaints(cfg: dict) -> pd.DataFrame:
    df = read_flat(resolve(cfg["paths"]["raw"]) / "FLAT_CMPL.txt", N_FIELDS, COLUMNS)
    for col in ("received_date", "incident_date"):
        df[col] = parse_dates(df[col])
    df["model_year"] = parse_years(df["model_year"])
    for col in ("crash", "fire"):
        df[col] = df[col].eq("Y")
    for col in ("injured", "deaths"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int16")
    return df
