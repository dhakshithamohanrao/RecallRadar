"""Read an NHTSA flat file: tab-delimited, no header, no quoting, UTF-8."""
import csv
from pathlib import Path

import pandas as pd


def read_flat(path: Path, n_fields: int, columns: dict[int, str]) -> pd.DataFrame:
    """Only the listed fields (1-based, as in the NHTSA dictionaries), all as text.

    Fields that are not listed, such as the VIN or dealer details, are never loaded.
    Rows with too few fields come back with empty strings.
    """
    usecols = [i - 1 for i in columns]
    df = pd.read_csv(path, sep="\t", header=None, names=range(n_fields), usecols=usecols,
                     dtype=str, quoting=csv.QUOTE_NONE, encoding="utf-8", keep_default_na=False)
    df = df.fillna("").rename(columns={i - 1: name for i, name in columns.items()})
    return df[list(columns.values())]


def parse_dates(s: pd.Series) -> pd.Series:
    """YYYYMMDD text to dates; anything invalid becomes missing."""
    return pd.to_datetime(s.where(s.str.fullmatch(r"\d{8}")), format="%Y%m%d", errors="coerce")


def parse_years(s: pd.Series) -> pd.Series:
    """Model years as Int64; 9999, blanks and impossible years become missing."""
    y = pd.to_numeric(s, errors="coerce")
    return y.where(y.between(1950, 2035)).astype("Int64")
